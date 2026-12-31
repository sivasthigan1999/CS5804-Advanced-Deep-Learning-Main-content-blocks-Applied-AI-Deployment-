"""Show a registered version's evaluation report and record a human approval decision."""

import argparse
import json

import boto3

from registry import package_by_version


def read_report(package):
    uri = package["ModelMetrics"]["ModelQuality"]["Statistics"]["S3Uri"]
    bucket, key = uri.removeprefix("s3://").split("/", 1)
    return json.loads(boto3.client("s3").get_object(Bucket=bucket, Key=key)["Body"].read())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--decision", choices=["Approved", "Rejected"], required=True)
    parser.add_argument("--reason", required=True, help="stored with the model version")
    parser.add_argument("--package-group", default="oncology-triage")
    args = parser.parse_args()
    client = boto3.client("sagemaker")
    package = package_by_version(client, args.package_group, args.version)
    report = read_report(package)
    for check in report["gate"]["checks"]:
        state = "pass" if check["passed"] else "FAIL"
        print(f"{state}  {check['metric']:<24} {check['value']:.3f}  (min {check['minimum']})")
    if args.decision == "Approved" and not report["gate"]["passed"]:
        raise SystemExit("refusing to approve a version whose report did not pass the gate")
    client.update_model_package(
        ModelPackageArn=package["ModelPackageArn"],
        ModelApprovalStatus=args.decision,
        ApprovalDescription=args.reason,
    )
    print(f"version {args.version}: {package['ModelApprovalStatus']} -> {args.decision}")
