"""SageMaker Pipeline: preprocess -> train -> evaluate -> gate -> register or fail.

The step layout follows the standard AWS evaluate/condition/register pattern. The gate is
built from ml/release_criteria.json, the same file the local gate uses.
"""

import sys
from pathlib import Path

from sagemaker.estimator import Estimator
from sagemaker.inputs import TrainingInput
from sagemaker.model import Model
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.processing import ProcessingInput, ProcessingOutput, ScriptProcessor
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.execution_variables import ExecutionVariables
from sagemaker.workflow.fail_step import FailStep
from sagemaker.workflow.functions import Join, JsonGet
from sagemaker.workflow.model_step import ModelStep
from sagemaker.workflow.parameters import ParameterString
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.steps import ProcessingStep, TrainingStep

ML_DIR = Path(__file__).resolve().parent.parent / "ml"
sys.path.insert(0, str(ML_DIR))
from gate import load_criteria  # noqa: E402

SKLEARN_TAG = "1.4-2-cpu-py3"
CODE_MOUNT = "/opt/ml/processing/ml"


def sklearn_image(region):
    # SDK 2.x does not know the 1.4-2 image yet, so take the regional registry account from
    # a version it does know and use the supported tag (1.2-1 is past its patch date).
    from sagemaker import image_uris

    known = image_uris.retrieve(
        "sklearn", region, version="1.2-1", py_version="py3", instance_type="ml.m5.large"
    )
    return known.rsplit(":", 1)[0] + ":" + SKLEARN_TAG


def build_pipeline(boto_session, role, bucket, name, package_group):
    region = boto_session.region_name
    session = PipelineSession(boto_session=boto_session, default_bucket=bucket)
    image = sklearn_image(region)

    data_uri = ParameterString("InputDataUri")
    processing_instance = ParameterString("ProcessingInstanceType", default_value="ml.t3.medium")
    training_instance = ParameterString("TrainingInstanceType", default_value="ml.m5.large")
    source_commit = ParameterString("SourceCommit", default_value="local")

    def processor(job):
        return ScriptProcessor(
            image_uri=image,
            command=["python3"],
            role=role,
            instance_count=1,
            instance_type=processing_instance,
            base_job_name=f"{name}-{job}",
            env={"ML_CODE_DIR": CODE_MOUNT},
            max_runtime_in_seconds=900,
            sagemaker_session=session,
        )

    def code_input():
        return ProcessingInput(source=str(ML_DIR), destination=CODE_MOUNT, input_name="ml-code")

    preprocess = ProcessingStep(
        name="Preprocess",
        step_args=processor("preprocess").run(
            code=str(ML_DIR / "preprocess.py"),
            inputs=[
                ProcessingInput(
                    source=data_uri, destination="/opt/ml/processing/input/data", input_name="data"
                ),
                code_input(),
            ],
            outputs=[
                ProcessingOutput(output_name=part, source=f"/opt/ml/processing/output/{part}")
                for part in ("train", "validation", "test")
            ],
            arguments=["--input", "/opt/ml/processing/input/data"],
        ),
    )

    def split_uri(part):
        outputs = preprocess.properties.ProcessingOutputConfig.Outputs
        return outputs[part].S3Output.S3Uri

    estimator = Estimator(
        image_uri=image,
        entry_point="train.py",
        source_dir=str(ML_DIR),
        role=role,
        instance_count=1,
        instance_type=training_instance,
        # SageMaker passes one-letter names as "-x", which argparse does not match to "--x".
        hyperparameters={"target-recall": 0.88, "inverse-regularization": 1.0},
        output_path=f"s3://{bucket}/models",
        max_run=900,
        sagemaker_session=session,
    )
    train = TrainingStep(
        name="Train",
        step_args=estimator.fit(
            {
                part: TrainingInput(split_uri(part), content_type="text/csv")
                for part in ("train", "validation")
            }
        ),
    )
    model_data = train.properties.ModelArtifacts.S3ModelArtifacts

    report = PropertyFile(name="Evaluation", output_name="evaluation", path="evaluation.json")
    report_uri = Join(
        on="/", values=[f"s3://{bucket}/evaluations", ExecutionVariables.PIPELINE_EXECUTION_ID]
    )
    evaluate = ProcessingStep(
        name="Evaluate",
        step_args=processor("evaluate").run(
            code=str(ML_DIR / "evaluate.py"),
            inputs=[
                ProcessingInput(
                    source=model_data, destination="/opt/ml/processing/model", input_name="model"
                ),
                ProcessingInput(
                    source=split_uri("test"),
                    destination="/opt/ml/processing/test",
                    input_name="test",
                ),
                code_input(),
            ],
            outputs=[
                ProcessingOutput(
                    output_name="evaluation",
                    source="/opt/ml/processing/evaluation",
                    destination=report_uri,
                )
            ],
        ),
        property_files=[report],
    )

    model = Model(
        image_uri=image,
        model_data=model_data,
        role=role,
        # train.py puts the serving code in the artifact, so no repack job is needed.
        env={
            "SAGEMAKER_PROGRAM": "inference.py",
            "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
        },
        sagemaker_session=session,
    )
    register = ModelStep(
        name="Register",
        step_args=model.register(
            content_types=["application/json"],
            response_types=["application/json"],
            inference_instances=["ml.m5.large"],
            transform_instances=["ml.m5.large"],
            model_package_group_name=package_group,
            approval_status="PendingManualApproval",
            description="Passed the automated release gate; waiting for human approval.",
            customer_metadata_properties={
                "source_commit": source_commit,
                "input_data": data_uri,
            },
            model_metrics=ModelMetrics(
                model_statistics=MetricsSource(
                    s3_uri=Join(on="/", values=[report_uri, "evaluation.json"]),
                    content_type="application/json",
                )
            ),
        ),
    )

    reject = FailStep(
        name="RejectCandidate",
        error_message=Join(
            on=" ",
            values=["Release gate failed, model not registered. Report:", report_uri],
        ),
    )
    gate = ConditionStep(
        name="ReleaseGate",
        conditions=[
            ConditionGreaterThanOrEqualTo(
                left=JsonGet(
                    step_name=evaluate.name, property_file=report, json_path=f"metrics.{metric}"
                ),
                right=rule["minimum"],
            )
            for metric, rule in load_criteria().items()
        ],
        if_steps=[register],
        else_steps=[reject],
    )
    return Pipeline(
        name=name,
        parameters=[data_uri, processing_instance, training_instance, source_commit],
        steps=[preprocess, train, evaluate, gate],
        sagemaker_session=session,
    )
