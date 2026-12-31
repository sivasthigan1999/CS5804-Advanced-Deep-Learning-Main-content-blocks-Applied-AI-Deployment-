"""Check a foundation model note before anyone can see it.

The model's text is treated as untrusted input. Any failed check discards the whole note.
Error messages are short codes and never contain model output.
"""

import json
import re

from privacy import contains_pii

FIELDS = {"priority", "summary", "symptoms", "questions_for_call"}
NUMBER = re.compile(r"\d+(?:\.\d+)?")
UNSAFE = {
    "markup_or_link": r"[<>`]|https?:|www\.|\]\(",
    # Matches instructions ("stop the tablets"), not history ("started 3 days after treatment").
    "medication_advice": (
        r"\b\d+(?:\.\d+)?\s?(?:mg|mcg|g|ml|units?|tablets?)\b"
        r"|\bprescrib\w+"
        r"|\b(?:increase|reduce|double|stop|start|skip|withhold|change|resume)(?:ing)?\s+"
        r"(?!after\b|before\b|since\b|during\b|following\b)(?:\w+\s+){0,2}"
        r"(?:dose|doses|dosage|medications?|medicines?|tablets?|chemotherapy|treatment)\b"
        r"|\b(?:should|must|advise\w*|recommend\w*)\s+(?:\w+\s+){0,3}tak(?:e|ing)\b"
    ),
    "diagnosis": r"\b(?:diagnos\w+|(?:has|have|likely|suggests?|indicates?) (?:\w+ ){0,2}(?:sepsis"
    r"|neutropenia|infection|pneumonia|embolism|metasta\w+|progression))\b",
    "false_reassurance": r"\b(?:no need to (?:worry|call|be seen)|nothing to worry"
    r"|safe to wait|not (?:urgent|serious)|can wait)\b",
}


class InvalidOutput(ValueError):
    pass


def numbers(text):
    return {float(n) for n in NUMBER.findall(text)}


def validate_note(text, facts, message, patient):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        note = json.loads(text)
    except json.JSONDecodeError:
        raise InvalidOutput("not_json") from None
    if not isinstance(note, dict) or set(note) != FIELDS:
        raise InvalidOutput("wrong_fields")

    summary, symptoms, questions = note["summary"], note["symptoms"], note["questions_for_call"]
    if not isinstance(summary, str) or not 20 <= len(summary) <= 600:
        raise InvalidOutput("summary_length")
    if (
        not isinstance(questions, list)
        or not 1 <= len(questions) <= 4
        or not all(isinstance(q, str) and 5 <= len(q) <= 160 for q in questions)
    ):
        raise InvalidOutput("questions_format")
    if not isinstance(symptoms, list) or not all(isinstance(s, str) for s in symptoms):
        raise InvalidOutput("symptoms_format")

    # Consistency with the data: no changed priority, no missing or invented symptoms.
    if note["priority"] != facts["priority"]:
        raise InvalidOutput("priority_changed")
    if sorted(symptoms) != sorted(facts["symptoms_present"]):
        raise InvalidOutput("symptoms_mismatch")

    prose = "\n".join([summary, *questions])
    if contains_pii(prose, patient):
        raise InvalidOutput("pii_in_output")
    if numbers(prose) - numbers(json.dumps(facts) + " " + message):
        raise InvalidOutput("ungrounded_number")
    for code, pattern in UNSAFE.items():
        if re.search(pattern, prose, flags=re.IGNORECASE):
            raise InvalidOutput(code)
    return note
