"""Lambda entry point: authenticated check-in -> priority -> safe handover note.

API Gateway verifies the caller's IAM signature before this code runs.
"""

import base64
import json
import time
import uuid

import boto3
from botocore.config import Config

import config
from notes import build_facts, draft_note, template_note
from privacy import PrivacyError, redact
from request import BadRequest, parse
from triage import decide, red_flags, score


def make_clients():
    def client(name, read_timeout):
        # One attempt each: the API has a hard time limit, so failing over beats retrying.
        settings = Config(
            connect_timeout=config.CONNECT_TIMEOUT_S,
            read_timeout=read_timeout,
            retries={"total_max_attempts": 1},
        )
        return boto3.client(name, config=settings)

    return {
        "sagemaker": client("sagemaker-runtime", config.ENDPOINT_TIMEOUT_S),
        "redaction": client("bedrock-runtime", config.PII_TIMEOUT_S),
        "bedrock": client("bedrock-runtime", config.FM_TIMEOUT_S),
    }


def read_body(event):
    body = event.get("body") or ""
    try:
        if event.get("isBase64Encoded"):
            body = base64.b64decode(body).decode("utf-8")
        return json.loads(body)
    except ValueError:  # malformed base64, text encoding or JSON
        raise BadRequest("body is not valid JSON") from None


def process(payload, clients, time_left_s):
    patient, checkin, message = parse(payload)
    flags = red_flags(checkin, message)
    prediction, model_error = None, None
    try:
        prediction = score(clients["sagemaker"], config.ENDPOINT_NAME, checkin)
    except Exception as error:  # any endpoint problem has the same safe outcome
        model_error = type(error).__name__
    priority, source = decide(prediction, flags)

    facts = build_facts(checkin, priority, flags, prediction)
    redactions = 0
    try:
        redaction = (config.REDACTION_GUARDRAIL_ID, config.REDACTION_GUARDRAIL_VERSION)
        safe_message, redactions = redact(message, patient, clients["redaction"], redaction)
    except PrivacyError as error:
        note, note_source, reason = template_note(facts), "template", f"privacy:{error}"
    else:
        guardrail = (config.GUARDRAIL_ID, config.GUARDRAIL_VERSION)
        note, note_source, reason = draft_note(
            clients["bedrock"], config.FM_MODEL_ID, guardrail, facts, safe_message, patient,
            time_left_s,
        )  # fmt: skip
    return {
        "priority": priority,
        "priority_source": source,
        "red_flags": flags,
        "model": prediction,
        "model_error": model_error,
        "note": note,
        "note_source": note_source,
        "note_fallback_reason": reason,
        "identifiers_removed": redactions,
        "requires_nurse_confirmation": True,
    }


def reply(status, body):
    return {
        "statusCode": status,
        "headers": {"content-type": "application/json", "cache-control": "no-store"},
        "body": json.dumps(body),
    }


CLIENTS = None


def handler(event, context):
    global CLIENTS
    started = time.monotonic()
    request_id = getattr(context, "aws_request_id", None) or str(uuid.uuid4())
    log = {"request_id": request_id}
    try:
        CLIENTS = CLIENTS or make_clients()
        result = process(
            read_body(event), CLIENTS, lambda: context.get_remaining_time_in_millis() / 1000
        )
        # Outcome codes only: no patient fields, message, prompt or note text is logged.
        for key in ("priority", "priority_source", "model_error", "note_source"):
            log[key] = result[key]
        log["note_fallback_reason"] = result["note_fallback_reason"]
        log["model_version"] = (result["model"] or {}).get("model_version")
        response = reply(200, {"request_id": request_id, **result})
    except BadRequest as error:
        response = reply(400, {"request_id": request_id, "error": str(error)})
    except Exception as error:
        log["error"] = type(error).__name__  # the exception text could contain patient data
        response = reply(500, {"request_id": request_id, "error": "internal error"})
    log["status"] = response["statusCode"]
    log["duration_ms"] = round((time.monotonic() - started) * 1000)
    print(json.dumps(log))
    return response
