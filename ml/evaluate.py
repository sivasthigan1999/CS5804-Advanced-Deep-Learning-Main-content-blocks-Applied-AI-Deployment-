"""Score the candidate on the untouched test split and write evaluation.json."""

import argparse
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, roc_auc_score

sys.path.insert(0, os.environ.get("ML_CODE_DIR", str(Path(__file__).parent)))
from features import TARGET, to_model_row  # noqa: E402
from gate import apply_gate  # noqa: E402

AGE_BANDS = {"18-49": (18, 49), "50-69": (50, 69), "70+": (70, 100)}


def rule_baseline(frame):
    """The red-flag rules the application applies even when no model is available."""
    return ((frame["temperature_c"] >= 38.0) | (frame["breathlessness_grade"] >= 3)).astype(int)


def evaluate(bundle, frame):
    y = frame[TARGET]
    rows = np.array([to_model_row(record) for record in frame.to_dict("records")])
    probability = bundle["model"].predict_proba(rows)[:, 1]
    predicted = pd.Series((probability >= bundle["threshold"]).astype(int), index=frame.index)
    recall_by_band = {}
    for band, (low, high) in AGE_BANDS.items():
        mask = frame["age"].between(low, high)
        recall_by_band[band] = float(recall_score(y[mask], predicted[mask], zero_division=0))
    recall = float(recall_score(y, predicted))
    rules_recall = float(recall_score(y, rule_baseline(frame)))
    metrics = {
        "recall": recall,
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "worst_age_band_recall": min(recall_by_band.values()),
        "recall_gain_over_rules": recall - rules_recall,
        "test_positives": int(y.sum()),
    }
    context = {
        "threshold": bundle["threshold"],
        "flagged_rate": float(predicted.mean()),
        "rules_recall": rules_recall,
        "recall_by_age_band": recall_by_band,
        "test_rows": len(frame),
    }
    return {"metrics": metrics, "context": context, "gate": apply_gate(metrics)}


def load_bundle(model_path):
    model_path = Path(model_path)
    archive = model_path / "model.tar.gz"
    if archive.exists():
        target = tempfile.mkdtemp()
        with tarfile.open(archive) as tar:
            # Older Python 3.10 patch releases have no extraction filter; the archive is our own.
            safe = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
            tar.extractall(target, **safe)
        model_path = Path(target)
    return joblib.load(model_path / "model.joblib")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/opt/ml/processing/model")
    parser.add_argument("--test", default="/opt/ml/processing/test")
    parser.add_argument("--output", default="/opt/ml/processing/evaluation")
    args = parser.parse_args()
    report = evaluate(load_bundle(args.model), pd.read_csv(Path(args.test) / "test.csv"))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation.json").write_text(json.dumps(report, indent=2))
    # A failing candidate is a valid evaluation result: the ConditionStep decides what happens.
    print(json.dumps(report, indent=2))
