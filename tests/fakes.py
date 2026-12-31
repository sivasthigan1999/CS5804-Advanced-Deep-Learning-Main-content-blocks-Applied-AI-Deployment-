"""Stand-ins for the AWS clients. Used by the tests and by scripts/local_demo.py."""

import io
import json


class FakeEndpoint:
    def __init__(self, urgent=True, error=None):
        self.urgent, self.error = urgent, error

    def invoke_endpoint(self, **_):
        if self.error:
            raise self.error
        body = {
            "probability": 0.97 if self.urgent else 0.02,
            "threshold": 0.24,
            "same_day_review": self.urgent,
            "top_factors": ["nausea_grade"] if self.urgent else [],
        }
        return {
            "Body": io.BytesIO(json.dumps(body).encode()),
            "InvokedProductionVariant": "model-v1",
        }


class FakeRedaction:
    """Masks the given names. Like the real service, it only masks when source is OUTPUT."""

    def __init__(self, names=(), error=None):
        self.names, self.error = names, error

    def apply_guardrail(self, content, source, **_):
        if self.error:
            raise self.error
        text = masked = content[0]["text"]["text"]
        for name in self.names if source == "OUTPUT" else ():
            masked = masked.replace(name, "{NAME}")
        if masked == text:
            return {"action": "NONE", "outputs": []}
        return {"action": "GUARDRAIL_INTERVENED", "outputs": [{"text": masked}]}


class FakeBedrock:
    """Returns the queued replies in order: a dict/str answer, a full response, or an error."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def converse(self, **request):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, dict) and "stopReason" in reply:
            return reply
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return {
            "stopReason": "end_turn",
            "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        }
