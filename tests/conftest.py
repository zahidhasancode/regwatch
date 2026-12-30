"""Shared test setup. `offline` is opt-in: the retrieval tests use it."""

from __future__ import annotations

import json
import socket
from typing import Any

import pytest
import requests

# Shaped like a LangSmith key, but not one.
FAKE_KEY = "lsv2_pt_" + "0" * 32 + "_" + "0" * 10

#: Variables that would make a test read a key from SSM or send a trace. A
#: developer's shell, or a .env loaded by a script under test, must not.
TRACING_ENV = (
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
    "LANGCHAIN_TRACING_V2",
    "LANGCHAIN_TRACING",
    "LANGSMITH_API_KEY",
    "LANGCHAIN_API_KEY",
    "LANGSMITH_ENDPOINT",
    "LANGCHAIN_ENDPOINT",
    "LANGSMITH_PROJECT",
    "LANGCHAIN_PROJECT",
    "REGWATCH_LANGSMITH_KEY_PARAM",
)


@pytest.fixture(autouse=True)
def _no_tracing_from_the_environment(monkeypatch):
    for name in TRACING_ENV:
        monkeypatch.delenv(name, raising=False)


class CapturingSession(requests.Session):
    """Records each request the LangSmith client makes, and answers 200."""

    def __init__(self) -> None:
        super().__init__()
        self.sent: list[dict[str, Any]] = []

    def request(self, method, url, *args, **kwargs):  # type: ignore[override]
        self.sent.append({"method": method, "url": url, "body": kwargs.get("data")})
        resp = requests.Response()
        resp.status_code = 200
        resp._content = b"{}"
        resp.headers["content-type"] = "application/json"
        resp.url = url
        return resp

    def bodies(self) -> str:
        return "\n".join(
            b.decode() if isinstance(b, bytes) else str(b)
            for b in (r["body"] for r in self.sent)
            if b is not None
        )

    def runs(self) -> dict[str, dict[str, Any]]:
        """Each run as LangSmith would hold it: its create merged with its update."""
        out: dict[str, dict[str, Any]] = {}
        for r in self.sent:
            if r["body"] is None or "/runs" not in r["url"]:
                continue
            body = json.loads(r["body"])
            run_id = body.get("id") or r["url"].rstrip("/").rsplit("/", 1)[-1]
            out.setdefault(run_id, {"id": run_id}).update(body)
        return out


@pytest.fixture
def langsmith_capture():
    """A tracing setup whose client records what it would send, and sends
    nothing: the real client and redaction, with the network swapped out."""
    from regwatch.agent.tracing import Tracing, make_client

    session = CapturingSession()
    client = make_client(
        FAKE_KEY,
        api_url="https://langsmith.invalid",
        session=session,
        auto_batch_tracing=False,
        info={"version": "0.0.0"},
    )
    return Tracing(client=client, project="regwatch-test"), session


@pytest.fixture
def offline(monkeypatch, tmp_path):
    """No network, no real AWS credentials, no index from the working copy.

    The fakes make no call; this is the guard that keeps an accidental real
    client from reaching Bedrock and spending money from a developer laptop.
    """

    def refuse(*args, **kwargs):
        raise OSError("network disabled in tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    for var in ("AWS_PROFILE", "AWS_DEFAULT_PROFILE", "AWS_SESSION_TOKEN", "REGWATCH_AWS_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-aws-credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("REGWATCH_INDEX_DIR", str(tmp_path / "no-index"))
    monkeypatch.delenv("REGWATCH_RETRIEVAL", raising=False)
