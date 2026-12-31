"""Prove that the expected version is live and behaves correctly on known cases."""

import argparse
import json
import time
from pathlib import Path

import boto3
from botocore.config import Config

from registry import live_version

GOLDEN = Path(__file__).resolve().parent.parent / "tests" / "golden_cases.json"


def invoke(runtime, endpoint, record, attempts=4):
    for attempt in range(attempts):  # the first call after a deployment is a cold start
        try:
            return runtime.invoke_endpoint(
                EndpointName=endpoint, ContentType="application/json", Body=json.dumps(record)
            )
        except Exception as error:
            if attempt == attempts - 1:
                raise
            print(f"attempt {attempt + 1} failed ({type(error).__name__}), retrying")
            time.sleep(10)


def verify(client, runtime, endpoint, expected):
    failures = []
    version, config, arn = live_version(client, endpoint)
    print(f"endpoint {endpoint} -> {config} -> {arn}")
    if version != expected:
        failures.append(f"endpoint resolves to version {version}, expected {expected}")
    for case in json.loads(GOLDEN.read_text()):
        response = invoke(runtime, endpoint, case["record"])
        served_by = response["InvokedProductionVariant"]
        prediction = json.loads(response["Body"].read())
        print(f"{case['name']}: {prediction} served by {served_by}")
        if served_by != f"model-v{expected}":
            failures.append(f"{case['name']}: served by {served_by}")
        if prediction["same_day_review"] is not case["same_day_review"]:
            failures.append(f"{case['name']}: wrong prediction")
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--endpoint", default="oncology-triage")
    args = parser.parse_args()
    problems = verify(
        boto3.client("sagemaker"),
        boto3.client("sagemaker-runtime", config=Config(read_timeout=60)),
        args.endpoint,
        args.version,
    )
    for problem in problems:
        print("FAILED:", problem)
    if problems:
        raise SystemExit(1)
    print(f"verified: version {args.version} is live")
