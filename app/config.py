import os

ENDPOINT_NAME = os.environ.get("ENDPOINT_NAME", "oncology-triage")
FM_MODEL_ID = os.environ.get("FM_MODEL_ID", "global.anthropic.claude-opus-5-5")
GUARDRAIL_ID = os.environ.get("GUARDRAIL_ID", "")
GUARDRAIL_VERSION = os.environ.get("GUARDRAIL_VERSION", "")
REDACTION_GUARDRAIL_ID = os.environ.get("REDACTION_GUARDRAIL_ID", "")
REDACTION_GUARDRAIL_VERSION = os.environ.get("REDACTION_GUARDRAIL_VERSION", "")

# API Gateway gives up at 30 s, so the dependency timeouts must add up to less than that.
CONNECT_TIMEOUT_S = 1
ENDPOINT_TIMEOUT_S = 8
PII_TIMEOUT_S = 3
FM_TIMEOUT_S = 13
FM_MAX_TOKENS = 2000
MAX_MESSAGE_CHARS = 1500
