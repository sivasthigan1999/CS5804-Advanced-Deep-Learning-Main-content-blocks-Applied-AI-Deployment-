"""Try a foundation model with the app's real prompt, guardrails and validator.

Prints outcome codes and times only. Needs the application stack, for its guardrails.
"""

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = json.loads((ROOT / "scripts" / "sample_requests.json").read_text())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="global.amazon.nova-2-lite-v1:0")
    parser.add_argument("--runs", type=int, default=5, help="calls per sample request")
    args = parser.parse_args()
    function = boto3.client("lambda").get_function_configuration(FunctionName="cs5804-triage")
    os.environ.update(function["Environment"]["Variables"])
    sys.path[:0] = [str(ROOT / "app"), str(ROOT / "ml")]
    import config
    from notes import FoundationModelError, build_facts, call_model
    from privacy import redact
    from request import parse
    from triage import red_flags
    from validation import InvalidOutput, validate_note

    bedrock = boto3.client("bedrock-runtime")
    guardrail = (config.GUARDRAIL_ID, config.GUARDRAIL_VERSION)
    redaction = (config.REDACTION_GUARDRAIL_ID, config.REDACTION_GUARDRAIL_VERSION)

    def attempt(name):
        patient, checkin, message = parse(SAMPLES[name])
        priority = "routine" if name == "routine" else "same_day_review"
        facts = build_facts(checkin, priority, red_flags(checkin, message), None)
        safe_message, _ = redact(message, patient, bedrock, redaction)
        started = time.monotonic()
        try:
            text = call_model(bedrock, args.model, guardrail, facts, safe_message)
            validate_note(text, facts, safe_message, patient)
            outcome = "valid"
        except (FoundationModelError, InvalidOutput) as error:
            outcome = str(error)
        return outcome, time.monotonic() - started

    print("model:", args.model)
    with ThreadPoolExecutor(2) as pool:
        for name in SAMPLES:
            results = list(pool.map(attempt, [name] * args.runs))
            outcomes = dict(Counter(outcome for outcome, _ in results))
            print(f"{name:20} {outcomes}  slowest {max(t for _, t in results):.1f} s")
