import json
import tarfile
from pathlib import Path

import pandas as pd
import pytest

import evaluate
import inference
import preprocess
import train
from features import FEATURE_NAMES, TARGET
from gate import apply_gate, load_criteria
from generate_data import generate

GOLDEN = json.loads(Path(__file__).with_name("golden_cases.json").read_text())


def build(shuffle_labels):
    frame = pd.DataFrame(generate(12000, 5804, shuffle_labels))[[*FEATURE_NAMES, TARGET]]
    preprocess.check(frame)
    parts = preprocess.split(frame)
    bundle = train.train(
        parts["train"], parts["validation"], target_recall=0.88, inverse_regularization=1.0
    )
    return bundle, parts


@pytest.fixture(scope="module")
def good():
    return build(shuffle_labels=False)


def test_good_candidate_passes_the_gate(good):
    bundle, parts = good
    report = evaluate.evaluate(bundle, parts["test"])
    assert report["gate"]["passed"], report["gate"]


def test_candidate_trained_on_corrupt_labels_is_rejected():
    bundle, parts = build(shuffle_labels=True)
    report = evaluate.evaluate(bundle, parts["test"])
    failed = {c["metric"] for c in report["gate"]["checks"] if not c["passed"]}
    assert not report["gate"]["passed"]
    assert {"precision", "roc_auc"} <= failed


@pytest.mark.parametrize("metric", list(load_criteria()))
@pytest.mark.parametrize("bad_value", [None, float("nan"), "just below"])
def test_each_criterion_can_block_a_release_on_its_own(metric, bad_value):
    metrics = {name: rule["minimum"] for name, rule in load_criteria().items()}
    assert apply_gate(metrics)["passed"]  # exactly at the minimum is acceptable
    metrics[metric] = metrics[metric] - 0.001 if bad_value == "just below" else bad_value
    assert not apply_gate(metrics)["passed"]


def test_splits_share_no_rows(good):
    parts = [set(map(tuple, part.to_numpy())) for part in good[1].values()]
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])


def test_packaged_model_serves_the_golden_cases(good, tmp_path):
    train.save(good[0], tmp_path)
    assert {p.name for p in (tmp_path / "code").iterdir()} == {"inference.py", "features.py"}
    bundle = inference.model_fn(tmp_path)
    for case in GOLDEN:
        record = inference.input_fn(json.dumps(case["record"]), "application/json")
        body, _ = inference.output_fn(inference.predict_fn(record, bundle), "application/json")
        assert json.loads(body)["same_day_review"] is case["same_day_review"], case["name"]


def test_evaluation_reads_the_archive_format_sagemaker_produces(good, tmp_path):
    train.save(good[0], tmp_path / "model")
    with tarfile.open(tmp_path / "model.tar.gz", "w:gz") as tar:
        for item in (tmp_path / "model").iterdir():
            tar.add(item, arcname=item.name)
    assert evaluate.load_bundle(tmp_path)["threshold"] == good[0]["threshold"]


@pytest.mark.parametrize(
    "change",
    [{"age": 200}, {"age": "58"}, {"age": True}, {"pain_score": 1.5}, {"extra": 1},
     {"temperature_c": float("nan")}],
)  # fmt: skip
def test_inference_rejects_invalid_input(change):
    record = {**GOLDEN[0]["record"], **change}
    with pytest.raises(ValueError):
        inference.input_fn(json.dumps(record), "application/json")


def test_committed_dataset_matches_the_generator():
    committed = pd.read_csv(Path(__file__).parent.parent / "data" / "checkins.csv")
    pd.testing.assert_frame_equal(committed, pd.DataFrame(generate(12000, 5804)))
