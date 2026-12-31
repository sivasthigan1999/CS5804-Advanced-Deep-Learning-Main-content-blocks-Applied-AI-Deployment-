"""Validate the raw CSV and write stratified train / validation / test splits."""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.environ.get("ML_CODE_DIR", str(Path(__file__).parent)))
from features import FEATURE_NAMES, FEATURES, TARGET  # noqa: E402


def check(frame):
    expected = [*FEATURE_NAMES, TARGET]
    if list(frame.columns) != expected:
        raise ValueError(f"unexpected columns: {list(frame.columns)}")
    if frame.isna().any().any():
        raise ValueError("dataset contains missing values")
    for name, (low, high, _) in FEATURES.items():
        if not frame[name].between(low, high).all():
            raise ValueError(f"{name} has values outside {low}..{high}")
    if set(frame[TARGET].unique()) != {0, 1}:
        raise ValueError("target must contain both classes, encoded 0/1")


def split(frame, seed=42):
    # Exact duplicates across splits would leak training rows into the release gate.
    frame = frame.drop_duplicates()
    train, rest = train_test_split(frame, test_size=0.4, stratify=frame[TARGET], random_state=seed)
    validation, test = train_test_split(
        rest, test_size=0.5, stratify=rest[TARGET], random_state=seed
    )
    return {"train": train, "validation": validation, "test": test}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="/opt/ml/processing/input")
    parser.add_argument("--output", default="/opt/ml/processing/output")
    args = parser.parse_args()
    source = Path(args.input)
    files = [source] if source.is_file() else sorted(source.glob("*.csv"))
    if len(files) != 1:
        raise SystemExit(f"expected exactly one CSV, found {len(files)}")
    data = pd.read_csv(files[0])
    check(data)
    for name, part in split(data).items():
        target = Path(args.output) / name
        target.mkdir(parents=True, exist_ok=True)
        part.to_csv(target / f"{name}.csv", index=False)
        print(f"{name}: rows={len(part)} positives={int(part[TARGET].sum())}")
