"""Deploy an approved model version to the serverless endpoint.

Rollback is the same operation with an older approved version: --version N.
--restore-config puts back an earlier endpoint configuration when verification fails.
"""

import argparse
import os
import time

import boto3
from botocore.exceptions import ClientError

from registry import live_version, resolve_approved


def endpoint_exists(client, endpoint):
    try:
        status = client.describe_endpoint(EndpointName=endpoint)["EndpointStatus"]
    except ClientError as error:
        if "Could not find" in error.response["Error"]["Message"]:
            return False
        raise
    if status == "Failed":  # AWS cannot update it, and CI has no permission to delete it
        raise SystemExit(f"endpoint {endpoint} is Failed: delete it, then deploy again")
    return True


def wait_for(client, endpoint, expected_config):
    client.get_waiter("endpoint_in_service").wait(
        EndpointName=endpoint, WaiterConfig={"Delay": 15, "MaxAttempts": 80}
    )
    # A failed update returns to InService on the OLD config, so the status alone is not proof.
    active = client.describe_endpoint(EndpointName=endpoint)["EndpointConfigName"]
    if active != expected_config:
        raise SystemExit(f"update failed: endpoint still uses {active}")


def deploy(client, package, endpoint, role, memory_mb=2048, suffix=None):
    version = package["ModelPackageVersion"]
    name = f"{endpoint}-v{version}-{suffix or int(time.time())}"
    tags = [{"Key": "project", "Value": "cs5804-triage"}]
    registered = package["InferenceSpecification"]["Containers"][0].get("Environment", {})
    client.create_model(
        ModelName=name,
        PrimaryContainer={
            "ModelPackageName": package["ModelPackageArn"],
            # Serverless containers do not run as root, so the serving code is installed where
            # the running Python process cannot find it. Point Python at the packaged copy.
            "Environment": {**registered, "PYTHONPATH": "/opt/ml/model/code"},
        },
        ExecutionRoleArn=role,
        Tags=tags,
    )
    client.create_endpoint_config(
        EndpointConfigName=name,
        ProductionVariants=[
            {
                # Returned with every invocation, so each response shows which version served it.
                "VariantName": f"model-v{version}",
                "ModelName": name,
                "ServerlessConfig": {"MemorySizeInMB": memory_mb, "MaxConcurrency": 5},
            }
        ],
        Tags=tags,
    )
    if endpoint_exists(client, endpoint):
        client.update_endpoint(EndpointName=endpoint, EndpointConfigName=name)
    else:
        client.create_endpoint(EndpointName=endpoint, EndpointConfigName=name, Tags=tags)
    return name


def write_output(**values):
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a") as handle:
            handle.writelines(f"{key}={value}\n" for key, value in values.items())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, help="default: newest approved version")
    parser.add_argument("--restore-config")
    parser.add_argument("--endpoint", default="oncology-triage")
    parser.add_argument("--package-group", default="oncology-triage")
    parser.add_argument("--role-arn", default=os.environ.get("SAGEMAKER_ROLE_ARN"))
    args = parser.parse_args()
    sm = boto3.client("sagemaker")

    if args.restore_config:
        sm.update_endpoint(EndpointName=args.endpoint, EndpointConfigName=args.restore_config)
        wait_for(sm, args.endpoint, args.restore_config)
        print("restored", args.restore_config)
        raise SystemExit(0)

    if not args.role_arn:
        parser.error("set --role-arn or SAGEMAKER_ROLE_ARN")
    target = resolve_approved(sm, args.package_group, args.version)
    previous = ""
    if endpoint_exists(sm, args.endpoint):
        old_version, previous, _ = live_version(sm, args.endpoint)
        print(f"currently live: version {old_version} ({previous})")
    # Written before the update so the workflow can restore it whatever happens next.
    write_output(version=target["ModelPackageVersion"], previous_config=previous)
    config = deploy(sm, target, args.endpoint, args.role_arn)
    wait_for(sm, args.endpoint, config)
    print(f"live: version {target['ModelPackageVersion']} ({config})")
