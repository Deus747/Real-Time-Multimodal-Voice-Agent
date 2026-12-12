"""Test-wide setup.

- Skip the server's startup GPU prewarm (llama-server spawn, shape warmups).
- Sessions get a deterministic `ScriptedEngine` instead of LFM3-VL + Kokoro, so session and
  transport tests do not depend on a running llama-server. Engine tests build `LFM3VLEngine`
  directly against a mock SSE server.
"""

import os

import pytest

os.environ.setdefault("VOICE_AGENT_PREWARM", "0")


@pytest.fixture(autouse=True)
def scripted_session_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.fakes import ScriptedEngine

    monkeypatch.setattr("backend.core.session.create_engine", lambda _config=None: ScriptedEngine())
