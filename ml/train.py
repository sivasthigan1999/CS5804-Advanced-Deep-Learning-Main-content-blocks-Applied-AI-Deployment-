"""Train the triage classifier and package it with its own inference code."""

import argparse
import json
import os
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import MODEL_INPUTS, TARGET, to_model_row


def choose_threshold(y_true, probability, target_recall):
    """Highest threshold that still reaches the target recall on validation data."""
    positives = np.sort(probability[y_true == 1])[::-1]
    needed = int(np.ceil(target_recall * len(positives)))
    return float(positives[needed - 1])


def model_matrix(frame):
    return np.array([to_model_row(record) for record in frame.to_dict("records")])


def train(train_frame, validation_frame, target_recall, inverse_regularization):
    model = make_pipeline(
        StandardScaler(), LogisticRegression(C=inverse_regularization, max_iter=1000)
    )
    model.fit(model_matrix(train_frame), train_frame[TARGET])
    probability = model.predict_proba(model_matrix(validation_frame))[:, 1]
    threshold = choose_threshold(validation_frame[TARGET].to_numpy(), probability, target_recall)
    return {"model": model, "threshold": threshold, "inputs": MODEL_INPUTS}


def save(bundle, model_dir):
    model_dir = Path(model_dir)
    code_dir = model_dir / "code"
    code_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_dir / "model.joblib")
    # Shipping the serving code inside the artifact means a rollback restores both together.
    for name in ("inference.py", "features.py"):
        shutil.copy(Path(__file__).parent / name, code_dir / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=os.environ.get("SM_CHANNEL_TRAIN"))
    parser.add_argument("--validation", default=os.environ.get("SM_CHANNEL_VALIDATION"))
    parser.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR"))
    parser.add_argument("--target-recall", type=float, default=0.88)
    parser.add_argument("--inverse-regularization", type=float, default=1.0)
    args = parser.parse_args()
    bundle = train(
        pd.read_csv(Path(args.train) / "train.csv"),
        pd.read_csv(Path(args.validation) / "validation.csv"),
        args.target_recall,
        args.inverse_regularization,
    )
    save(bundle, args.model_dir)
    print(json.dumps({"threshold": round(bundle["threshold"], 4)}))
