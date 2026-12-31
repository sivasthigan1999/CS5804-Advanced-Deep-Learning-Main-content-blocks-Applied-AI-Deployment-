"""Save the current AWS state as evidence files, with the account ID masked."""

import argparse
import json
from pathlib import Path

import boto3

from registry import list_versions, live_version

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="oncology-triage")
    parser.add_argument("--output", default="evidence/cloud")
    args = parser.parse_args()
    account = boto3.client("sts").get_caller_identity()["Account"]
    sm = boto3.client("sagemaker")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    def save(filename, data):
        text = json.dumps(data, indent=2, default=str).replace(account, "<account-id>")
        (output / filename).write_text(text + "\n")
        print("wrote", output / filename)

    executions = sm.list_pipeline_executions(PipelineName=args.name)["PipelineExecutionSummaries"]
    save("pipeline_executions.json", [
        {
            **execution,
            "Steps": sm.list_pipeline_execution_steps(
                PipelineExecutionArn=execution["PipelineExecutionArn"], SortOrder="Ascending"
            )["PipelineExecutionSteps"],
        }
        for execution in executions[:5]
    ])  # fmt: skip
    save("model_versions.json", [
        {
            key: package.get(key)
            for key in ("ModelPackageVersion", "ModelApprovalStatus", "ApprovalDescription",
                        "CreationTime", "ModelMetrics", "CustomerMetadataProperties")
        }
        for package in (
            sm.describe_model_package(ModelPackageName=v["ModelPackageArn"])
            for v in list_versions(sm, args.name)
        )
    ])  # fmt: skip
    version, config, arn = live_version(sm, args.name)
    save("live_endpoint.json", {
        "endpoint": args.name, "config": config, "model_package": arn, "version": version,
        "status": sm.describe_endpoint(EndpointName=args.name)["EndpointStatus"],
    })  # fmt: skip
