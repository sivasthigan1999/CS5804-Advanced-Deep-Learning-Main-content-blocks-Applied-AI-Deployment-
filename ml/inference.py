"""SageMaker serving handlers. Packaged inside model.tar.gz by train.py."""

import json
import os

import joblib
import numpy as np

from features import FEATURE_NAMES, to_model_row, validate_record


def model_fn(model_dir):
    return joblib.load(os.path.join(model_dir, "model.joblib"))


def input_fn(body, content_type):
    if content_type != "application/json":
        raise ValueError("content type must be application/json")
    return validate_record(json.loads(body))


def predict_fn(record, bundle):
    row = np.array([to_model_row(record)])
    scaler, classifier = bundle["model"][0], bundle["model"][-1]
    probability = float(bundle["model"].predict_proba(row)[0, 1])
    contribution = scaler.transform(row)[0] * classifier.coef_[0]
    ranked = sorted(zip(FEATURE_NAMES, contribution, strict=True), key=lambda item: -item[1])
    return {
        "probability": round(probability, 4),
        "threshold": round(bundle["threshold"], 4),
        "same_day_review": probability >= bundle["threshold"],
        "top_factors": [name for name, value in ranked[:3] if value > 0.5],
    }


def output_fn(prediction, accept):
    return json.dumps(prediction), "application/json"
