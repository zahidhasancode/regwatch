"""The API key check. A placeholder must stop a run before the first call, and
no error may ever contain the key itself."""

from __future__ import annotations

import pytest

from regwatch.agent.llm import (
    DEFAULT_KEY_PARAMETER,
    ApiKeyError,
    api_key_from_ssm,
    check_api_key,
)

# Shaped like a key, but not one.
FAKE_KEY = "sk-ant-api03-" + "x" * 80


class StubSSM:
    def __init__(self, value: str):
        self.value = value
        self.asked: list[tuple[str, bool]] = []

    def get_parameter(self, *, Name: str, WithDecryption: bool) -> dict:  # noqa: N803 - boto3's names
        self.asked.append((Name, WithDecryption))
        return {"Parameter": {"Name": Name, "Value": self.value}}


def test_a_key_shaped_value_passes():
    assert check_api_key(f"  {FAKE_KEY}\n", source="test") == FAKE_KEY


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "PLACEHOLDER-SET-ME-WITH-THE-CLI",
        # The docs' example, pasted into SSM verbatim on 2026-12-05.
        "sk-ant-...",
        "sk-ant-api03-...",
        "not-a-key-" + "x" * 60,
        "sk-ant-short",
    ],
)
def test_placeholders_are_refused(value):
    with pytest.raises(ApiKeyError, match="placeholder"):
        check_api_key(value, source="test")


def test_the_error_names_the_source_but_never_the_value():
    secret = "sk-ant-" + "s3cr3t" * 2
    with pytest.raises(ApiKeyError) as err:
        check_api_key(secret, source="SSM parameter /x")
    assert "SSM parameter /x" in str(err.value)
    assert secret not in str(err.value)


def test_ssm_is_read_decrypted_from_the_terraform_parameter():
    ssm = StubSSM(FAKE_KEY)
    assert api_key_from_ssm(client=ssm) == FAKE_KEY
    assert ssm.asked == [(DEFAULT_KEY_PARAMETER, True)]


def test_a_placeholder_in_ssm_is_refused():
    with pytest.raises(ApiKeyError, match=DEFAULT_KEY_PARAMETER):
        api_key_from_ssm(client=StubSSM("sk-ant-..."))
