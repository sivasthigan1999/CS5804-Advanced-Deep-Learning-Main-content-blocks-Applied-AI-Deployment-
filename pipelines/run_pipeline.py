"""Upload the dataset, create or update the pipeline, start it and wait for the result."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import boto3

from pipeline import build_pipeline

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role-arn", default=os.environ.get("SAGEMAKER_ROLE_ARN"))
    parser.add_argument("--bucket", default=os.environ.get("ARTIFACT_BUCKET"))
    parser.add_argument("--name", default="oncology-triage")
    parser.add_argument("--package-group", default="oncology-triage")
    parser.add_argument("--data", default="data/checkins.csv")
    parser.add_argument("--commit", default=os.environ.get("GITHUB_SHA", "local"))
    parser.add_argument("--processing-instance", default="ml.t3.medium")
    parser.add_argument(
        "--training-instance", default=os.environ.get("TRAINING_INSTANCE", "ml.m5.large")
    )
    args = parser.parse_args()
    if not args.role_arn or not args.bucket:
        parser.error("set --role-arn and --bucket, or SAGEMAKER_ROLE_ARN and ARTIFACT_BUCKET")

    session = boto3.Session()
    data = Path(args.data)
    digest = hashlib.sha256(data.read_bytes()).hexdigest()[:12]
    key = f"datasets/{digest}/{data.name}"  # content-addressed, so every model traces to its data
    session.client("s3").upload_file(str(data), args.bucket, key)

    pipeline = build_pipeline(session, args.role_arn, args.bucket, args.name, args.package_group)
    pipeline.upsert(role_arn=args.role_arn)
    sagemaker = session.client("sagemaker")
    execution = sagemaker.start_pipeline_execution(
        PipelineName=args.name,
        PipelineParameters=[
            {"Name": "InputDataUri", "Value": f"s3://{args.bucket}/{key}"},
            {"Name": "ProcessingInstanceType", "Value": args.processing_instance},
            {"Name": "TrainingInstanceType", "Value": args.training_instance},
            {"Name": "SourceCommit", "Value": args.commit},
        ],
    )["PipelineExecutionArn"]
    print("started", execution)
    while True:
        state = sagemaker.describe_pipeline_execution(PipelineExecutionArn=execution)
        if state["PipelineExecutionStatus"] not in ("Executing", "Stopping"):
            break
        time.sleep(20)
    steps = sagemaker.list_pipeline_execution_steps(
        PipelineExecutionArn=execution, SortOrder="Ascending"
    )["PipelineExecutionSteps"]
    for step in steps:
        detail = step.get("FailureReason") or json.dumps(step.get("Metadata", {}))
        print(f"{step['StepName']:<28} {step['StepStatus']:<10} {detail}")
    print("pipeline", state["PipelineExecutionStatus"])
    raise SystemExit(state["PipelineExecutionStatus"] != "Succeeded")
