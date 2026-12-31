"""Build the real pipeline definition with a mocked S3 and check how the gate is wired."""

import json
from pathlib import Path

import boto3
import pytest
from moto import mock_aws

from gate import load_criteria

ROLE = "arn:aws:iam::123456789012:role/test"


@pytest.fixture(scope="module")
def definition():
    from pipeline import build_pipeline

    with pytest.MonkeyPatch.context() as patch, mock_aws():
        for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
            patch.setenv(name, "testing")
        session = boto3.Session(region_name="us-east-1")
        session.client("s3").create_bucket(Bucket="test-bucket")
        built = build_pipeline(session, ROLE, "test-bucket", "triage", "triage-group")
        return json.loads(built.definition())


@pytest.fixture(scope="module")
def steps(definition):
    return {step["Name"]: step for step in definition["Steps"]}


def test_nothing_is_registered_outside_the_gate(steps):
    assert set(steps) == {"Preprocess", "Train", "Evaluate", "ReleaseGate"}
    assert not any(step["Type"] == "RegisterModel" for step in steps.values())


def test_gate_registers_or_fails(steps):
    gate = steps["ReleaseGate"]["Arguments"]
    assert [step["Type"] for step in gate["IfSteps"]] == ["RegisterModel"]
    assert [step["Type"] for step in gate["ElseSteps"]] == ["Fail"]


def test_gate_uses_every_criterion_from_the_shared_file(steps):
    wired = {
        c["LeftValue"]["Std:JsonGet"]["Path"].removeprefix("metrics."): c["RightValue"]
        for c in steps["ReleaseGate"]["Arguments"]["Conditions"]
        if c["Type"] == "GreaterThanOrEqualTo"
    }
    assert wired == {name: rule["minimum"] for name, rule in load_criteria().items()}


def test_new_versions_wait_for_a_person(steps):
    package = steps["ReleaseGate"]["Arguments"]["IfSteps"][0]["Arguments"]
    assert package["ModelApprovalStatus"] == "PendingManualApproval"
    container = package["InferenceSpecification"]["Containers"][0]
    assert container["Environment"]["SAGEMAKER_PROGRAM"] == "inference.py"
    assert container["Image"].endswith("sagemaker-scikit-learn:1.4-2-cpu-py3")
    assert (
        package["ModelMetrics"]["ModelQuality"]["Statistics"]["ContentType"] == "application/json"
    )


def test_test_split_reaches_only_the_evaluation(steps):
    assert "ProcessingOutputConfig.Outputs['test']" not in json.dumps(steps["Train"])
    assert "ProcessingOutputConfig.Outputs['test']" in json.dumps(steps["Evaluate"])


def test_training_script_accepts_the_pipeline_hyperparameters(steps):
    source = (Path(__file__).parent.parent / "ml" / "train.py").read_text()
    names = [
        n for n in steps["Train"]["Arguments"]["HyperParameters"] if not n.startswith("sagemaker_")
    ]
    assert names and all(len(n) > 1 and f'"--{n}"' in source for n in names)
