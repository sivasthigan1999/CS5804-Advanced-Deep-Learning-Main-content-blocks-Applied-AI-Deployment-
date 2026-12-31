"""The release gate. One criteria file drives this check and the pipeline ConditionStep."""

import json
import math
from pathlib import Path

CRITERIA_FILE = Path(__file__).with_name("release_criteria.json")


def load_criteria(path=CRITERIA_FILE):
    return json.loads(Path(path).read_text())


def apply_gate(metrics, criteria=None):
    """Return {'passed': bool, 'checks': [...]}. Missing or NaN metrics fail."""
    checks = []
    for name, rule in (criteria or load_criteria()).items():
        value = metrics.get(name)
        ok = value is not None and math.isfinite(value) and value >= rule["minimum"]
        checks.append({"metric": name, "value": value, "minimum": rule["minimum"], "passed": ok})
    return {"passed": all(c["passed"] for c in checks), "checks": checks}
