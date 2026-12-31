"""Run the application locally without an AWS account.

REAL here: the trained classifier with its serving code, triage rules, redaction, prompt
construction, output validation and fallbacks.
SIMULATED here: all Bedrock responses, for redaction and for the note (tests/fakes.py). This
output is therefore not evidence of a foundation model call; use scripts/invoke.py for that.
"""

import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
for folder in ("app", "ml", "tests"):
    sys.path.insert(0, str(ROOT / folder))
os.environ.update(
    GUARDRAIL_ID="simulated", GUARDRAIL_VERSION="1",
    REDACTION_GUARDRAIL_ID="simulated", REDACTION_GUARDRAIL_VERSION="1",
)  # fmt: skip

from botocore.exceptions import ReadTimeoutError  # noqa: E402

import handler  # noqa: E402
import inference  # noqa: E402
from fakes import FakeBedrock, FakeEndpoint, FakeRedaction  # noqa: E402

SAMPLES = json.loads((ROOT / "scripts" / "sample_requests.json").read_text())


class LocalModel:
    """Serves the real model artifact through the real SageMaker handlers, in process."""

    def __init__(self, model_dir):
        self.bundle = inference.model_fn(model_dir)

    def invoke_endpoint(self, Body, ContentType, **_):
        prediction = inference.predict_fn(inference.input_fn(Body, ContentType), self.bundle)
        body, _ = inference.output_fn(prediction, ContentType)
        return {"Body": io.BytesIO(body.encode()), "InvokedProductionVariant": "local-model"}


def train_model(work):
    def run(script, *flags):
        subprocess.run([sys.executable, ROOT / "ml" / script, *flags], check=True,
                       capture_output=True)  # fmt: skip

    run("preprocess.py", "--input", ROOT / "data" / "checkins.csv", "--output", work)
    run("train.py", "--train", work / "train", "--validation", work / "validation",
        "--model-dir", work / "model")  # fmt: skip
    return LocalModel(work / "model")


def scenario(title, case, model, bedrock, names=()):
    print(f"\n=== {title}")
    handler.CLIENTS = {
        "sagemaker": model, "redaction": FakeRedaction(names), "bedrock": bedrock,
    }  # fmt: skip
    context = SimpleNamespace(aws_request_id="local", get_remaining_time_in_millis=lambda: 28000)
    response = handler.handler({"body": json.dumps(SAMPLES[case])}, context)
    if bedrock.requests:
        sent = bedrock.requests[0]["messages"][0]["content"][-1]["guardContent"]["text"]["text"]
        print("message after redaction:", sent)
    print("HTTP", response["statusCode"], json.dumps(json.loads(response["body"]), indent=2))


if __name__ == "__main__":
    print(__doc__)
    note = {
        "priority": "same_day_review",
        "summary": "The patient reports being sick since yesterday and keeping down only sips of "
        "water. Temperature is 37.7 C, 9 days after treatment.",
        "symptoms": ["fever", "nausea", "pain", "fatigue", "breathlessness", "diarrhoea",
                     "reduced_intake"],
        "questions_for_call": ["When did the patient last pass urine?"],
    }  # fmt: skip
    unsafe = {**note, "summary": "The patient should take 2 extra anti-sickness tablets."}
    blocked = {
        "stopReason": "guardrail_intervened",
        "trace": {"filters": [{"type": "PROMPT_ATTACK", "action": "BLOCKED"}]},
    }
    timeout = ReadTimeoutError(endpoint_url="bedrock (simulated)")
    down = FakeEndpoint(error=TimeoutError())
    with tempfile.TemporaryDirectory() as tmp:
        model = train_model(Path(tmp))
        scenario("Normal case: PII removed, valid note returned", "normal", model,
                 FakeBedrock(note), ["Nimal"])  # fmt: skip
        scenario("Model output gives medication advice twice: discarded", "normal", model,
                 FakeBedrock(unsafe, unsafe), ["Nimal"])  # fmt: skip
        scenario("Prompt injection: guardrail blocks, priority unchanged", "prompt_injection",
                 model, FakeBedrock(blocked))  # fmt: skip
        scenario("Foundation model timeout: template note", "normal", model,
                 FakeBedrock(timeout), ["Nimal"])  # fmt: skip
        scenario("ML endpoint and foundation model both down: manual review", "routine", down,
                 FakeBedrock(timeout))  # fmt: skip
