"""Request validation. Error messages never repeat submitted values."""

from config import MAX_MESSAGE_CHARS
from features import validate_record

PATIENT_FIELDS = {"name", "mrn", "date_of_birth", "phone", "email"}


class BadRequest(ValueError):
    pass


def parse(payload):
    if not isinstance(payload, dict) or set(payload) != {"patient", "checkin", "message"}:
        raise BadRequest("body must contain exactly: patient, checkin, message")
    patient, message = payload["patient"], payload["message"]
    if not isinstance(patient, dict) or not {"name", "mrn"} <= set(patient) <= PATIENT_FIELDS:
        raise BadRequest(f"patient needs name and mrn; allowed fields: {sorted(PATIENT_FIELDS)}")
    if not all(isinstance(v, str) and 0 < len(v.strip()) <= 200 for v in patient.values()):
        raise BadRequest("patient fields must be non-empty strings of at most 200 characters")
    if not isinstance(message, str) or len(message) > MAX_MESSAGE_CHARS:
        raise BadRequest(f"message must be a string of at most {MAX_MESSAGE_CHARS} characters")
    try:
        checkin = validate_record(payload["checkin"])
    except ValueError as error:
        raise BadRequest(str(error)) from None
    return patient, checkin, message.strip()
