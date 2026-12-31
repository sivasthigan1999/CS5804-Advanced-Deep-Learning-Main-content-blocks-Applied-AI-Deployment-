"""Approval, deployment and rollback against a mocked SageMaker control plane."""

import io
import json

import boto3
import pytest
from moto import mock_aws

import verify_deployment
from deploy_model import deploy, wait_for
from registry import live_version, resolve_approved

GROUP = ENDPOINT = "oncology-triage"
ROLE = "arn:aws:iam::123456789012:role/test"


@pytest.fixture
def sm():
    with mock_aws():
        client = boto3.client("sagemaker", region_name="us-east-1")
        client.create_model_package_group(ModelPackageGroupName=GROUP)
        for status in ("Approved", "Approved", "PendingManualApproval"):
            client.create_model_package(
                ModelPackageGroupName=GROUP,
                ModelApprovalStatus=status,
                InferenceSpecification={
                    "Containers": [{"Image": "image", "ModelDataUrl": "s3://bucket/model.tar.gz"}],
                    "SupportedContentTypes": ["application/json"],
                    "SupportedResponseMIMETypes": ["application/json"],
                },
            )

        # moto does not implement UpdateEndpoint, so replace the endpoint in place instead.
        def update_endpoint(EndpointName, EndpointConfigName):
            client.delete_endpoint(EndpointName=EndpointName)
            client.create_endpoint(EndpointName=EndpointName, EndpointConfigName=EndpointConfigName)

        client.update_endpoint = update_endpoint
        yield client


class Runtime:
    """Answers like the endpoint does, using whichever version is live."""

    def __init__(self, sm, broken=False):
        self.sm, self.broken = sm, broken

    def invoke_endpoint(self, Body, **_):
        urgent = json.loads(Body)["nausea_grade"] == 3
        return {
            "InvokedProductionVariant": f"model-v{live_version(self.sm, ENDPOINT)[0]}",
            "Body": io.BytesIO(json.dumps({"same_day_review": urgent != self.broken}).encode()),
        }


def release(sm, version=None):
    package = resolve_approved(sm, GROUP, version)
    name = deploy(sm, package, ENDPOINT, ROLE, suffix=f"t{len(sm.list_models()['Models'])}")
    wait_for(sm, ENDPOINT, name)
    return name


def test_newest_approved_version_is_chosen_not_the_newest(sm):
    assert resolve_approved(sm, GROUP)["ModelPackageVersion"] == 2


def test_unapproved_version_cannot_be_deployed(sm):
    with pytest.raises(SystemExit, match="not Approved"):
        resolve_approved(sm, GROUP, 3)


def test_unknown_version_is_refused(sm):
    with pytest.raises(SystemExit, match="not found"):
        resolve_approved(sm, GROUP, 99)


def test_rollback_to_previous_version_is_deployed_and_verified(sm):
    release(sm)
    assert verify_deployment.verify(sm, Runtime(sm), ENDPOINT, 2) == []
    release(sm, version=1)
    assert live_version(sm, ENDPOINT)[0] == 1
    assert verify_deployment.verify(sm, Runtime(sm), ENDPOINT, 1) == []


def test_verification_detects_the_wrong_version_and_wrong_predictions(sm):
    release(sm, version=1)
    assert any("expected 2" in p for p in verify_deployment.verify(sm, Runtime(sm), ENDPOINT, 2))
    problems = verify_deployment.verify(sm, Runtime(sm, broken=True), ENDPOINT, 1)
    assert sum("wrong prediction" in p for p in problems) == 2


def test_serving_code_is_importable_and_registered_settings_are_kept(sm):
    package = resolve_approved(sm, GROUP)
    package["InferenceSpecification"]["Containers"][0]["Environment"] = {"A": "registered"}
    name = deploy(sm, package, ENDPOINT, ROLE, suffix="env")
    environment = sm.describe_model(ModelName=name)["PrimaryContainer"]["Environment"]
    assert environment == {"A": "registered", "PYTHONPATH": "/opt/ml/model/code"}


def test_failed_endpoint_is_reported_clearly(sm, monkeypatch):
    monkeypatch.setattr(sm, "describe_endpoint", lambda **_: {"EndpointStatus": "Failed"})
    with pytest.raises(SystemExit, match="is Failed: delete it"):
        release(sm)


def test_silent_fallback_to_the_old_config_is_reported(sm):
    release(sm, version=1)
    with pytest.raises(SystemExit, match="update failed"):
        wait_for(sm, ENDPOINT, "a-config-that-never-became-active")
