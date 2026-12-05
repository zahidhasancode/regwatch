"""Shared fixtures. `offline` is opt-in: the retrieval tests use it, the rest of
the suite is unchanged."""

from __future__ import annotations

import socket

import pytest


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
