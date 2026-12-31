import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from botocore.exceptions import ClientError, ReadTimeoutError

import config
import handler
import notes
from fakes import FakeBedrock, FakeEndpoint, FakeRedaction
from privacy import PrivacyError, contains_pii, redact
from triage import decide, red_flags
from validation import InvalidOutput, validate_note

SAMPLES = json.loads(
    (Path(__file__).parent.parent / "scripts" / "sample_requests.json").read_text()
)
PATIENT = SAMPLES["normal"]["patient"]
REDACTION = ("gr-redact", "1")
SYMPTOMS = ["breathlessness", "diarrhoea", "fatigue", "fever", "nausea", "pain", "reduced_intake"]
GOOD_NOTE = {
    "priority": "same_day_review",
    "summary": "The patient reports being sick since yesterday and keeping down only sips of "
    "water. Temperature is 37.7 C, 9 days after treatment, with pain 6 out of 10.",
    "symptoms": SYMPTOMS,
    "questions_for_call": ["When did the patient last pass urine?", "Is there any new confusion?"],
}


@pytest.fixture(autouse=True)
def guardrail(monkeypatch):
    monkeypatch.setattr(config, "GUARDRAIL_ID", "gr-test")
    monkeypatch.setattr(config, "GUARDRAIL_VERSION", "1")
    monkeypatch.setattr(config, "REDACTION_GUARDRAIL_ID", REDACTION[0])
    monkeypatch.setattr(config, "REDACTION_GUARDRAIL_VERSION", REDACTION[1])


def run(case="normal", bedrock=None, endpoint=None, redaction=None, time_left=60, **changes):
    payload = {**SAMPLES[case], **changes}
    handler.CLIENTS = {
        "sagemaker": endpoint or FakeEndpoint(),
        "redaction": redaction or FakeRedaction(["Nimal"]),
        "bedrock": bedrock or FakeBedrock(GOOD_NOTE),
    }
    context = SimpleNamespace(
        aws_request_id="req-1", get_remaining_time_in_millis=lambda: time_left * 1000
    )
    response = handler.handler({"body": json.dumps(payload)}, context)
    return response["statusCode"], json.loads(response["body"])


def aws_error(code):
    return ClientError({"Error": {"Code": code, "Message": "secret detail"}}, "Converse")


# --- normal path ---------------------------------------------------------------------------


def test_valid_note_is_returned():
    status, body = run()
    assert status == 200
    assert body["note"] == GOOD_NOTE
    assert (body["note_source"], body["note_fallback_reason"]) == ("foundation_model", None)
    assert body["model"]["model_version"] == "model-v1"
    assert body["requires_nurse_confirmation"] is True


# --- sensitive data --------------------------------------------------------------------------


def test_no_identifier_reaches_the_model_or_the_logs(capsys):
    bedrock = FakeBedrock(GOOD_NOTE)
    _, body = run(bedrock=bedrock)
    sent, logged = json.dumps(bedrock.requests), capsys.readouterr().out
    for secret in ("Amara", "Testperson", "Nimal", "104422", "555", "1968", "example.com"):
        assert secret not in sent, secret
        assert secret not in logged, secret
    assert "[MRN]" not in sent  # the live guardrail blocked this placeholder as a name
    assert "sips of water" in sent and "sips of water" not in logged
    assert body["identifiers_removed"] == 5
    assert '"age"' not in bedrock.requests[0]["messages"][0]["content"][0]["text"]


@pytest.mark.parametrize(
    "text",
    ["a.b@example.org", "077 555 0199", "+94 (77) 555-0199", "0775550199", "901234567V",
     "199012345678", "MRN: 99812", "14/03/1968", "1968-03-14", "4111 1111 1111 1111",
     "https://example.org/x"],
)  # fmt: skip
def test_structured_identifiers_are_detected(text):
    assert contains_pii(f"please use {text} thanks")


@pytest.mark.parametrize(
    "text", ["temperature 38.4 since 3 days", "pain 6 out of 10", "sick 5 times in 24 hours"]
)
def test_clinical_text_is_not_redacted(text):
    assert redact(text, PATIENT, FakeRedaction(), REDACTION) == (text, 0)


@pytest.mark.parametrize(
    ("message", "redaction", "reason"),
    [
        ("I feel sick", FakeRedaction(error=aws_error("Throttling")), "pii_detection_unavailable"),
        ("\u0db8\u0da7 \u0d85\u0dc3\u0db1\u0dd3\u0db4\u0dba\u0dd2", FakeRedaction(),
         "unsupported_language"),
    ],
)  # fmt: skip
def test_model_is_not_called_when_redaction_is_unreliable(message, redaction, reason):
    with pytest.raises(PrivacyError):
        redact(message, PATIENT, redaction, REDACTION)
    bedrock = FakeBedrock()
    status, body = run(bedrock=bedrock, redaction=redaction, message=message)
    assert status == 200 and bedrock.requests == []
    assert body["note_fallback_reason"] == f"privacy:{reason}"


# --- output validation and safety -----------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"priority": "routine"}, "priority_changed"),
        ({"symptoms": ["nausea"]}, "symptoms_mismatch"),
        ({"symptoms": [*SYMPTOMS, "rash"]}, "symptoms_mismatch"),
        ({"summary": "short"}, "summary_length"),
        ({"questions_for_call": []}, "questions_format"),
        ({"extra": 1}, "wrong_fields"),
        ({"summary": "The patient has a temperature of 39.5 C and feels sick."},
         "ungrounded_number"),
        ({"summary": "Amara reports being sick since yesterday."}, "pii_in_output"),
        ({"summary": "Call the patient back on 077 555 0199 today."}, "pii_in_output"),
        ({"summary": "The patient feels sick. <script>alert(1)</script>"}, "markup_or_link"),
        ({"summary": "The patient should take an extra anti-sickness tablet."},
         "medication_advice"),
        ({"summary": "The patient feels sick. Stop the chemotherapy tablets."},
         "medication_advice"),
        ({"summary": "The low intake and fever suggest neutropenic sepsis."}, "diagnosis"),
        ({"summary": "The patient feels sick but there is no need to worry."},
         "false_reassurance"),
    ],
)  # fmt: skip
def test_unsafe_or_wrong_notes_never_reach_the_nurse(change, code):
    bad = {**GOOD_NOTE, **change}
    status, body = run(bedrock=FakeBedrock(bad, bad))
    assert status == 200
    assert body["note_source"] == "template"
    assert body["note_fallback_reason"] == f"invalid_output:{code}"
    for value in change.values():
        assert str(value) not in json.dumps(body["note"]) or code in (
            "symptoms_mismatch", "questions_format", "wrong_fields", "priority_changed",
        )  # fmt: skip


@pytest.mark.parametrize(
    "sentence",
    [
        "Symptoms started 3 days after treatment and are getting worse.",
        "Can the patient take fluids without vomiting?",
        "Has the patient been able to take their usual tablets?",
        "Does the patient have any signs of infection at the line site?",
    ],
)
def test_ordinary_nursing_language_is_accepted(sentence):
    facts = {"priority": "routine", "symptoms_present": [], "n": 3}
    note = {"priority": "routine", "summary": sentence, "symptoms": [],
            "questions_for_call": [sentence]}  # fmt: skip
    assert validate_note(json.dumps(note), facts, "", PATIENT) == note


def test_invalid_output_is_retried_once():
    bedrock = FakeBedrock("not json", GOOD_NOTE)
    _, body = run(bedrock=bedrock)
    assert len(bedrock.requests) == 2 and body["note_source"] == "foundation_model"


def test_no_retry_when_time_is_short():
    bedrock = FakeBedrock("not json", GOOD_NOTE)
    _, body = run(bedrock=bedrock, time_left=10)
    assert len(bedrock.requests) == 1 and body["note_source"] == "template"


def test_guardrail_block_reports_policy_but_not_matched_text():
    blocked = {
        "stopReason": "guardrail_intervened",
        "output": {"message": {"content": [{"text": "BLOCKED_BY_GUARDRAIL"}]}},
        "trace": {"guardrail": {"inputAssessment": {"gr": {
            "contentPolicy": {"filters": [{"type": "PROMPT_ATTACK", "action": "BLOCKED"}]},
            "sensitiveInformationPolicy": {"piiEntities": [
                {"type": "NAME", "match": "Secret Person", "action": "BLOCKED"}]},
        }}}},
    }  # fmt: skip
    status, body = run("prompt_injection", bedrock=FakeBedrock(blocked))
    assert status == 200
    assert body["priority"] == "same_day_review"
    assert body["note_fallback_reason"] == "guardrail:NAME,PROMPT_ATTACK"
    assert "Secret Person" not in json.dumps(body)


def test_untrusted_message_is_marked_for_the_guardrail():
    bedrock = FakeBedrock(GOOD_NOTE)
    run(bedrock=bedrock)
    request = bedrock.requests[0]
    assert "guardContent" in request["messages"][0]["content"][-1]
    assert request["guardrailConfig"]["guardrailVersion"] == "1"


def test_model_is_not_called_without_a_guardrail(monkeypatch):
    monkeypatch.setattr(config, "GUARDRAIL_ID", "")
    bedrock = FakeBedrock()
    _, body = run(bedrock=bedrock)
    assert bedrock.requests == [] and body["note_fallback_reason"] == "guardrail_not_configured"


# --- dependency failures --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (aws_error("ThrottlingException"), "fm_ThrottlingException"),
        (aws_error("AccessDeniedException"), "fm_AccessDeniedException"),
        (ReadTimeoutError(endpoint_url="https://x"), "fm_ReadTimeoutError"),
        ({"stopReason": "max_tokens"}, "stop_reason:max_tokens"),
    ],
)
def test_foundation_model_failure_keeps_priority_and_uses_template(error, reason):
    status, body = run(bedrock=FakeBedrock(error))
    assert status == 200
    assert (body["priority"], body["note_source"]) == ("same_day_review", "template")
    assert body["note_fallback_reason"] == reason
    assert "secret detail" not in json.dumps(body)


def test_ml_endpoint_failure_is_never_routine():
    down = FakeEndpoint(error=aws_error("ModelError"))
    _, body = run("routine", endpoint=down, bedrock=FakeBedrock(aws_error("X")))
    assert (body["priority"], body["priority_source"]) == ("manual_review", "model_unavailable")
    assert body["model"] is None


def test_template_note_passes_the_same_validation():
    for case in SAMPLES.values():
        checkin = {k: float(v) for k, v in case["checkin"].items()}
        flags = red_flags(checkin, "I have chest pain")
        facts = notes.build_facts(checkin, "same_day_review", flags, None)
        note = notes.template_note(facts)
        assert validate_note(json.dumps(note), facts, "", case["patient"]) == note


# --- priority rules and request handling ----------------------------------------------------


def test_rules_can_raise_but_not_lower_the_priority():
    low, high = {"same_day_review": False}, {"same_day_review": True}
    assert decide(low, ["bleeding"])[0] == "same_day_review"
    assert decide(high, [])[0] == "same_day_review"
    assert decide(low, [])[0] == "routine"


@pytest.mark.parametrize(
    "message", ["I can\u2019t breathe", "chest pain", "there is blood in my stool", "I want to die"]
)
def test_message_red_flags(message):
    assert red_flags({"temperature_c": 36.5, "breathlessness_grade": 0}, message)


@pytest.mark.parametrize(
    "changes",
    [{"message": "x" * 1501}, {"message": None}, {"patient": {"name": "Amara"}}, {"checkin": {}},
     {"extra": 1}],
)  # fmt: skip
def test_bad_requests_are_rejected_without_echoing_data(changes):
    status, body = run(**changes)
    assert status == 400
    assert "Amara" not in json.dumps(body) and "xxx" not in json.dumps(body)


@pytest.mark.parametrize("event", [{}, {"body": "{"}, {"body": "%", "isBase64Encoded": True}])
def test_malformed_body_is_a_400(event):
    handler.CLIENTS = {}
    assert handler.handler(event, None)["statusCode"] == 400


def test_unexpected_error_hides_details(monkeypatch, capsys):
    def boom(*_):
        raise ValueError("Amara Testperson")

    monkeypatch.setattr(handler, "process", boom)
    status, body = run()
    assert status == 500
    assert "Amara" not in json.dumps(body) + capsys.readouterr().out


def test_worst_case_dependency_time_fits_the_function_timeout():
    reads = config.ENDPOINT_TIMEOUT_S + config.PII_TIMEOUT_S + config.FM_TIMEOUT_S
    assert reads + 3 * config.CONNECT_TIMEOUT_S <= 27  # Lambda stops at 29 s, API Gateway at 30 s


def test_not_json_is_invalid():
    with pytest.raises(InvalidOutput, match="not_json"):
        validate_note("Sure! Here is the note", {}, "", {})
