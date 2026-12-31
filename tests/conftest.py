import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for folder in ("ml", "app", "pipelines", "scripts"):
    sys.path.insert(0, str(ROOT / folder))


@pytest.fixture(autouse=True)
def no_real_aws(monkeypatch):
    """Fake credentials: a test that forgets to mock AWS fails instead of reaching an account."""
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.setenv(name, "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
