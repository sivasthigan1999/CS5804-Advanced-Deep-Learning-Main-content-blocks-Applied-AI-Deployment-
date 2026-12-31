"""Generate the synthetic symptom check-in dataset. No real patient data is involved.

The label comes from a hand-written risk formula plus noise. It is NOT clinically
validated; it only gives the pipeline a realistic, imbalanced learning problem.
"""

import argparse
import csv
import math
import random
from pathlib import Path

from features import FEATURE_NAMES, TARGET

# Higher means less label noise. This is a design choice, so the resulting metrics show that
# the release process works; they say nothing about performance on real patients.
LABEL_SHARPNESS = 2.4


def clamp(value, low, high):
    return max(low, min(high, value))


def make_row(rng):
    days = rng.randint(0, 28)
    # Blood counts are typically lowest 7-14 days after treatment, so infection risk rises.
    nadir = 1 if 7 <= days <= 14 else 0
    fever = rng.random() < (0.16 if nadir else 0.06)
    row = {
        "age": int(clamp(rng.gauss(61, 13), 18, 95)),
        "cycle_number": rng.randint(1, 8),
        "days_since_treatment": days,
        "temperature_c": round(clamp(rng.gauss(38.3 if fever else 36.8, 0.4), 35.5, 41.0), 1),
        "nausea_grade": rng.choices([0, 1, 2, 3], [45, 30, 18, 7])[0],
        "pain_score": int(clamp(rng.gauss(3, 2.3), 0, 10)),
        "fatigue_grade": rng.choices([0, 1, 2, 3], [25, 38, 27, 10])[0],
        "breathlessness_grade": rng.choices([0, 1, 2, 3], [66, 21, 9, 4])[0],
        "diarrhoea_episodes_24h": int(clamp(rng.expovariate(0.75), 0, 15)),
        "oral_intake_pct": int(clamp(rng.gauss(75, 20), 0, 100)),
        "recent_admission": int(rng.random() < 0.14),
    }
    logit = (
        -6.3
        + 2.6 * max(0.0, row["temperature_c"] - 37.2)
        + 1.0 * nadir * (row["temperature_c"] >= 37.8)
        + 1.35 * row["breathlessness_grade"]
        + 0.65 * row["nausea_grade"]
        + 0.28 * row["pain_score"]
        + 0.35 * row["fatigue_grade"]
        + 0.42 * row["diarrhoea_episodes_24h"]
        + 0.03 * (80 - row["oral_intake_pct"])
        + 0.8 * row["recent_admission"]
        + 0.02 * (row["age"] - 60)
    )
    row[TARGET] = int(rng.random() < 1 / (1 + math.exp(-LABEL_SHARPNESS * logit)))
    return row


def generate(rows, seed, shuffle_labels=False):
    rng = random.Random(seed)
    data = [make_row(rng) for _ in range(rows)]
    if shuffle_labels:
        labels = [r[TARGET] for r in data]
        rng.shuffle(labels)
        for row, label in zip(data, labels, strict=True):
            row[TARGET] = label
    return data


def write_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*FEATURE_NAMES, TARGET])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=5804)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--shuffle-labels",
        action="store_true",
        help="simulate an upstream labelling fault, used to demonstrate a failed gate",
    )
    args = parser.parse_args()
    data = generate(args.rows, args.seed, args.shuffle_labels)
    write_csv(data, args.output)
    print(f"{len(data)} rows, positive rate {sum(r[TARGET] for r in data) / len(data):.3f}")
