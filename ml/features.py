"""Feature contract shared by training, evaluation and inference.

Keep this module free of third-party imports: it is packaged inside every model
artifact, so a registered model version always carries the contract it was trained on.
"""

TARGET = "same_day_review"

# name -> (min, max, is_integer). Values outside the range are rejected, not clipped.
FEATURES = {
    "age": (18, 100, True),
    "cycle_number": (1, 20, True),
    "days_since_treatment": (0, 60, True),
    "temperature_c": (34.0, 42.0, False),
    "nausea_grade": (0, 3, True),
    "pain_score": (0, 10, True),
    "fatigue_grade": (0, 3, True),
    "breathlessness_grade": (0, 3, True),
    "diarrhoea_episodes_24h": (0, 20, True),
    "oral_intake_pct": (0, 100, True),
    "recent_admission": (0, 1, True),
}
FEATURE_NAMES = list(FEATURES)

# Temperature is only a risk signal above normal, so the model sees the excess, not the raw value.
NORMAL_TEMPERATURE_C = 37.2
MODEL_INPUTS = ["fever_excess" if n == "temperature_c" else n for n in FEATURE_NAMES]


def validate_record(record):
    """Return the record as an ordered dict of floats, or raise ValueError."""
    if not isinstance(record, dict):
        raise ValueError("record must be an object")
    missing = [n for n in FEATURE_NAMES if n not in record]
    unknown = [n for n in record if n not in FEATURES]
    if missing or unknown:
        # Unknown key names come from the caller, so report only how many there were.
        raise ValueError(f"missing features: {missing}; unknown feature count: {len(unknown)}")
    clean = {}
    for name, (low, high, is_int) in FEATURES.items():
        value = record[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number")
        if not low <= value <= high:  # also rejects NaN
            raise ValueError(f"{name} must be between {low} and {high}")
        if is_int and value != int(value):
            raise ValueError(f"{name} must be a whole number")
        clean[name] = float(value)
    return clean


def to_model_row(record):
    """Turn a validated record (or any mapping with the raw features) into model inputs."""
    return [
        max(0.0, record[n] - NORMAL_TEMPERATURE_C) if n == "temperature_c" else float(record[n])
        for n in FEATURE_NAMES
    ]
