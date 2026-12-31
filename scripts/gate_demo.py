"""Run the real preprocess, train, evaluate and gate code locally on two datasets.

1. The project dataset: the candidate must pass.
2. The same generator with shuffled labels, as after an upstream labelling fault: must fail.
Exits non-zero if either result is not the expected one.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ML = ROOT / "ml"


def run(script, **options):
    flags = [item for key, value in options.items() for item in (f"--{key}", str(value))]
    subprocess.run([sys.executable, str(ML / script), *flags], check=True, capture_output=True)


def candidate(data, work):
    run("preprocess.py", input=data, output=work)
    run("train.py", train=work / "train", validation=work / "validation",
        **{"model-dir": work / "model"})  # fmt: skip
    run("evaluate.py", model=work / "model", test=work / "test", output=work / "evaluation")
    return json.loads((work / "evaluation" / "evaluation.json").read_text())


def show(title, report):
    print(f"\n{title}")
    for check in report["gate"]["checks"]:
        state = "pass" if check["passed"] else "FAIL"
        print(f"  {state}  {check['metric']:<24} {check['value']:8.3f}  (min {check['minimum']})")
    outcome = "register, pending approval" if report["gate"]["passed"] else "reject, not registered"
    print(f"  => {outcome}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", help="directory for the two evaluation reports")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        bad_data = tmp / "bad.csv"
        subprocess.run(
            [sys.executable, str(ML / "generate_data.py"), "--output", str(bad_data),
             "--shuffle-labels"],
            check=True, capture_output=True,
        )  # fmt: skip
        good = candidate(ROOT / "data" / "checkins.csv", tmp / "good")
        bad = candidate(bad_data, tmp / "bad")
    show("Candidate A: project dataset", good)
    show("Candidate B: shuffled labels", bad)
    if args.save:
        folder = Path(args.save)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "gate_pass_evaluation.json").write_text(json.dumps(good, indent=2) + "\n")
        (folder / "gate_fail_evaluation.json").write_text(json.dumps(bad, indent=2) + "\n")
    if not good["gate"]["passed"] or bad["gate"]["passed"]:
        raise SystemExit("\nunexpected gate result")
    print("\nThe gate behaved as expected for both candidates.")
