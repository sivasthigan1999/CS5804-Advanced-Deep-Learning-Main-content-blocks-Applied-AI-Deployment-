"""Remove identifiers before anything is sent to the foundation model.

Order: structured patterns (whole email addresses before the names inside them), then the
patient's own known identifiers, then names and places found by a Bedrock guardrail. A final
scan must be clean or the call is refused.
"""

import re

PATTERNS = {
    "EMAIL": r"[\w.+-]+@[\w-]+\.[\w.-]+",
    "URL": r"\b(?:https?://|www\.)\S+",
    # Not "[MRN]": the guardrail mistakes that placeholder for a person's name.
    "RECORD_NUMBER": r"\bMRN[\s:#-]*[A-Z0-9-]{4,}\b",
    "NATIONAL_ID": r"\b(?:\d{9}[VvXx]|\d{12})\b",  # Sri Lankan NIC, old and new formats
    "CARD": r"\b(?:\d[ -]?){13,19}\b",
    "PHONE": r"(?<![\w.])\+?\(?\d(?:[\s().-]{0,2}\d){8,13}(?!\w)",
    "DATE": r"\b(?:\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}|\d{4}-\d{2}-\d{2})\b",
}


class PrivacyError(RuntimeError):
    """Redaction could not be completed, so the text must not leave the application."""


def redact_known(text, patient):
    for field, value in patient.items():
        parts = [value]
        label = "RECORD_NUMBER" if field == "mrn" else field.upper()
        if field == "name":
            parts += [p for p in re.split(r"[\s.]+", value) if len(p) >= 3]
        for part in sorted(parts, key=len, reverse=True):
            text = re.sub(
                rf"(?<!\w){re.escape(part)}(?!\w)", f"[{label}]", text, flags=re.IGNORECASE
            )
    return text


def redact_patterns(text):
    for label, pattern in PATTERNS.items():
        text = re.sub(pattern, f"[{label}]", text, flags=re.IGNORECASE)
    return text


def redact_entities(text, bedrock, guardrail):
    """Mask names, places and account details with a Bedrock guardrail that only anonymises."""
    result = bedrock.apply_guardrail(
        guardrailIdentifier=guardrail[0],
        guardrailVersion=guardrail[1],
        source="OUTPUT",  # masking is only applied in this direction; INPUT returns no match
        content=[{"text": {"text": text}}],
    )
    if result["action"] == "NONE":
        return text
    # Masked values come back as {NAME}; use the same [NAME] style as the other passes.
    return re.sub(r"\{([A-Z_]+)\}", r"[\1]", result["outputs"][0]["text"])


def contains_pii(text, patient=None):
    """Local check, also used on foundation model output. Needs no network call."""
    return redact_patterns(text) != text or redact_known(text, patient or {}) != text


def redact(text, patient, bedrock, guardrail):
    """Return (safe_text, placeholder_count) or raise PrivacyError."""
    if not text:
        return "", 0
    letters = [c for c in text if c.isalpha()]
    if sum(c.isascii() for c in letters) < 0.8 * len(letters):
        raise PrivacyError("unsupported_language")  # name detection only covers English here
    safe = redact_known(redact_patterns(text), patient)
    if not all(guardrail):
        raise PrivacyError("pii_detection_not_configured")
    try:
        safe = redact_entities(safe, bedrock, guardrail)
    except Exception as error:
        raise PrivacyError("pii_detection_unavailable") from error
    if contains_pii(safe, patient):
        raise PrivacyError("residual_pii")
    return safe, len(re.findall(r"\[[A-Z_]+\]", safe))
