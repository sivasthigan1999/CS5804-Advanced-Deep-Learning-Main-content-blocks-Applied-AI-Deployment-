"""Decide the priority. The foundation model has no part in this decision."""

import json
import re

# Illustrative safety rules for a prototype; a real service needs clinically approved ones.
MESSAGE_RED_FLAGS = {
    "chest pain": r"\bchest (pain|tightness)\b",
    "difficulty breathing": r"\b(can'?t|cannot|struggling to|hard to) breathe?\b",
    "bleeding": r"\b(bleeding|blood in|vomiting blood)\b",
    "confusion or collapse": r"\b(confused|collapsed?|passed out|fainted)\b",
    "possible self-harm": r"\b(kill myself|end my life|want to die|suicidal|harm myself)\b",
}


def red_flags(checkin, message):
    flags = []
    if checkin["temperature_c"] >= 38.0:
        flags.append("temperature 38.0 C or above")
    if checkin["breathlessness_grade"] >= 3:
        flags.append("severe breathlessness")
    text = message.lower().replace("\u2019", "'")
    flags += [name for name, pattern in MESSAGE_RED_FLAGS.items() if re.search(pattern, text)]
    return flags


def score(client, endpoint, checkin):
    response = client.invoke_endpoint(
        EndpointName=endpoint,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(checkin),
    )
    result = json.loads(response["Body"].read())
    if not isinstance(result.get("same_day_review"), bool):
        raise ValueError("unexpected response from the model endpoint")
    if not 0 <= result["probability"] <= 1:
        raise ValueError("probability out of range")
    return {
        "same_day_review": result["same_day_review"],
        "probability": result["probability"],
        "top_factors": [str(f) for f in result.get("top_factors", [])],
        "model_version": response.get("InvokedProductionVariant", "unknown"),
    }


def decide(prediction, flags):
    """Rules can only raise the priority. Without a prediction the result is never routine."""
    if flags:
        return "same_day_review", "red_flag_rules"
    if prediction is None:
        return "manual_review", "model_unavailable"
    return ("same_day_review" if prediction["same_day_review"] else "routine"), "ml_model"
