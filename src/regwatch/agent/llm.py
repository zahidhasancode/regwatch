"""Model access, behind an interface thin enough to fake.

The graph never imports a provider SDK. It takes an `LLM`, which means the whole
agent runs in tests and in CI with a scripted fake: no API key, no network, no
cost, and deterministic results. Swapping Anthropic for Bedrock is a constructor
argument, not a code change.

Usage is reported by the provider and passed straight to the recorder. Cost is
never estimated here — the price table derives it from reported tokens, so a
cost figure always traces to a real usage number.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class LLMReply:
    text: str
    model: str
    tokens_in: int = 0
    tokens_out: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    stop_reason: str | None = None


class LLM(Protocol):
    model: str

    def complete(self, system: str, user: str, *, max_tokens: int = 1024) -> LLMReply: ...


class BudgetExceeded(RuntimeError):
    """A run hit its ceiling and was abandoned.

    Raised rather than silently truncated: a brief produced by an agent that ran
    out of budget half way is worse than no brief, because it looks complete.
    """


@dataclass
class Budget:
    """Per-run ceilings. Checked before each call, so one runaway loop cannot
    empty the account."""

    max_tokens: int = 120_000
    max_calls: int = 25
    tokens_used: int = 0
    calls_made: int = 0

    def check(self) -> None:
        if self.calls_made >= self.max_calls:
            raise BudgetExceeded(f"call ceiling reached ({self.max_calls})")
        if self.tokens_used >= self.max_tokens:
            raise BudgetExceeded(f"token ceiling reached ({self.tokens_used}/{self.max_tokens})")

    def record(self, reply: LLMReply) -> None:
        self.calls_made += 1
        self.tokens_used += reply.tokens_in + reply.tokens_out

    def reset(self) -> None:
        """Start a new run's count. The ceilings are per run: one agent runs
        many documents, and counting across them stopped the first full-corpus
        run after its 25th call, with 462 documents never assessed."""
        self.calls_made = 0
        self.tokens_used = 0

    @property
    def remaining_tokens(self) -> int:
        return max(0, self.max_tokens - self.tokens_used)


# --------------------------------------------------------------------- fakes


@dataclass
class ScriptedLLM:
    """A fake that replays queued replies and remembers what it was asked.

    Tests assert on `prompts` to check, for example, that retrieved text was
    delimited before it reached the model.
    """

    replies: list[str] = field(default_factory=list)
    model: str = "mock"
    tokens_in: int = 1000
    tokens_out: int = 120
    prompts: list[tuple[str, str]] = field(default_factory=list)
    default: str = "{}"

    def complete(self, system: str, user: str, *, max_tokens: int = 1024) -> LLMReply:
        self.prompts.append((system, user))
        text = self.replies.pop(0) if self.replies else self.default
        return LLMReply(
            text=text,
            model=self.model,
            tokens_in=self.tokens_in,
            tokens_out=self.tokens_out,
        )


@dataclass
class FailingLLM:
    """Always raises. For testing that a provider outage is recorded, not swallowed."""

    model: str = "mock"
    error: str = "provider unavailable"

    def complete(self, system: str, user: str, *, max_tokens: int = 1024) -> LLMReply:
        raise RuntimeError(self.error)


# ----------------------------------------------------------------- providers


@dataclass
class AnthropicLLM:
    """Anthropic Messages API. Imported lazily so the package installs and tests
    without the SDK."""

    model: str = "claude-haiku-4-5"
    api_key: str | None = None
    _client: Any = field(default=None, repr=False)

    def _ensure(self) -> Any:
        if self._client is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - depends on extras
                raise RuntimeError(
                    "The anthropic package is not installed. Run: make install-agent"
                ) from exc
            self._client = (
                anthropic.Anthropic(api_key=self.api_key) if self.api_key else anthropic.Anthropic()
            )
        return self._client

    def complete(self, system: str, user: str, *, max_tokens: int = 1024) -> LLMReply:
        client = self._ensure()
        message = client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(
            block.text for block in message.content if getattr(block, "type", "") == "text"
        )
        usage = message.usage
        return LLMReply(
            text=text,
            model=getattr(message, "model", self.model),
            tokens_in=getattr(usage, "input_tokens", 0),
            tokens_out=getattr(usage, "output_tokens", 0),
            cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
            stop_reason=getattr(message, "stop_reason", None),
        )


# ---------------------------------------------------------------- the API key

#: Values that have been found standing in for a key. The second is the
#: Terraform placeholder; the third is the example in the docs, which was once
#: pasted into SSM verbatim and is exactly the kind of mistake this catches.
PLACEHOLDER_KEYS = frozenset({"", "PLACEHOLDER-SET-ME-WITH-THE-CLI", "sk-ant-..."})

#: The SSM parameter Terraform creates for the key.
DEFAULT_KEY_PARAMETER = "/regwatch-dev/anthropic_api_key"


class ApiKeyError(RuntimeError):
    """The key is missing or is a placeholder. The message never contains it."""


def check_api_key(value: str | None, *, source: str) -> str:
    """Return the key if it looks like one, else raise without echoing it.

    A placeholder that reaches the provider fails with a 401 deep inside the
    first run; failing here says where the bad value came from instead.
    """
    key = (value or "").strip()
    if key in PLACEHOLDER_KEYS or "..." in key or not key.startswith("sk-ant-") or len(key) < 40:
        raise ApiKeyError(
            f"The Anthropic API key from {source} is missing or a placeholder "
            f"({len(key)} characters), not a real key."
        )
    return key


def api_key_from_ssm(name: str = DEFAULT_KEY_PARAMETER, *, client: Any = None) -> str:
    """Read the key from SSM Parameter Store, where Terraform keeps it.

    `client` is a boto3 SSM client; tests pass a stub. The value is checked
    before it is returned, so a placeholder never reaches the provider.
    """
    if client is None:  # pragma: no cover - needs AWS credentials
        import boto3

        client = boto3.client("ssm")
    value = client.get_parameter(Name=name, WithDecryption=True)["Parameter"]["Value"]
    return check_api_key(value, source=f"SSM parameter {name}")


# -------------------------------------------------------------------- parsing

_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def parse_json(text: str, *, default: dict[str, Any] | None = None) -> dict[str, Any]:
    """Pull a JSON object out of a model reply.

    Models wrap JSON in prose and fences however they feel. Rather than demand
    perfection in the prompt and fail hard when it is not met, this tries the
    obvious recoveries and reports a parse failure as data, so a malformed reply
    becomes a recorded failure mode rather than a crash.
    """
    candidates = [text.strip()]

    fenced = _FENCE.search(text)
    if fenced:
        candidates.insert(0, fenced.group(1).strip())

    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(parsed, dict):
            return parsed

    return default if default is not None else {"_parse_error": text[:400]}
