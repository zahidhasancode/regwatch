"""Model prices, in one place so a price change is a one-line edit.

Prices are USD per 1M tokens. Keep `AS_OF` current: every cost figure the project
publishes is only as trustworthy as this table, so it is checked before each
write-up rather than assumed.

Cache pricing follows the Anthropic model: writing to the cache costs more than a
normal input token, reading from it costs much less. Providers that do not charge
separately for cache reads leave `cache_read` equal to `input`.
"""

from __future__ import annotations

from dataclasses import dataclass

AS_OF = "2026-11-29"


@dataclass(frozen=True)
class Price:
    """USD per 1M tokens."""

    input: float
    output: float
    cache_write: float | None = None
    cache_read: float | None = None

    def cost(
        self,
        *,
        tokens_in: int = 0,
        tokens_out: int = 0,
        cache_write_tokens: int = 0,
        cache_read_tokens: int = 0,
    ) -> float:
        """Cost in USD for one call. Unpriced cache fields fall back to `input`."""
        write_rate = self.cache_write if self.cache_write is not None else self.input
        read_rate = self.cache_read if self.cache_read is not None else self.input
        return (
            tokens_in * self.input
            + tokens_out * self.output
            + cache_write_tokens * write_rate
            + cache_read_tokens * read_rate
        ) / 1_000_000


# Keyed by the model id the provider returns, so a run records what actually ran
# rather than what was requested. Add aliases rather than renaming.
PRICES: dict[str, Price] = {
    # --- Anthropic (direct API) ---
    "claude-haiku-4-5": Price(input=1.00, output=5.00, cache_write=1.25, cache_read=0.10),
    "claude-sonnet-4-5": Price(input=3.00, output=15.00, cache_write=3.75, cache_read=0.30),
    "claude-opus-4-5": Price(input=5.00, output=25.00, cache_write=6.25, cache_read=0.50),
    # --- Amazon Bedrock (same families, priced separately) ---
    "eu.anthropic.claude-haiku-4-5-v1:0": Price(input=1.00, output=5.00),
    "eu.anthropic.claude-sonnet-4-5-v1:0": Price(input=3.00, output=15.00),
    # --- Amazon Bedrock embeddings: input only, there is no output ---
    # eu-south-2 on-demand, read from the AWS Pricing API on 2026-12-05
    # ($0.000021 per 1K tokens). The same model is ten times dearer in
    # eu-central-1 ($0.0002 per 1K), so the region is part of the price.
    "amazon.titan-embed-text-v2:0": Price(input=0.021, output=0.0),
    # --- Local / test ---
    "mock": Price(input=0.0, output=0.0),
}

# Short names used in config, resolved to the ids above.
ALIASES: dict[str, str] = {
    "haiku": "claude-haiku-4-5",
    "sonnet": "claude-sonnet-4-5",
    "opus": "claude-opus-4-5",
    "bedrock-haiku": "eu.anthropic.claude-haiku-4-5-v1:0",
    "bedrock-sonnet": "eu.anthropic.claude-sonnet-4-5-v1:0",
    # The API answers a request for an alias with the dated snapshot that
    # served it. Seen on the first real call, 2026-12-05: every step of the
    # first real run would otherwise have raised UnknownModelError. Added one
    # by one as observed, never by pattern: a new snapshot may be priced
    # differently, and guessing that is what this table exists to prevent.
    "claude-haiku-4-5-20251001": "claude-haiku-4-5",
}


class UnknownModelError(KeyError):
    """Raised when a model has no price. Never guess a price — fix the table."""


def resolve(model: str) -> str:
    return ALIASES.get(model, model)


def price_for(model: str) -> Price:
    key = resolve(model)
    try:
        return PRICES[key]
    except KeyError as exc:
        raise UnknownModelError(
            f"No price for model {key!r}. Add it to PRICES in telemetry/pricing.py "
            f"(table as of {AS_OF}) rather than letting the run report a cost of zero."
        ) from exc


def cost_usd(
    model: str,
    *,
    tokens_in: int = 0,
    tokens_out: int = 0,
    cache_write_tokens: int = 0,
    cache_read_tokens: int = 0,
) -> float:
    return price_for(model).cost(
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cache_write_tokens=cache_write_tokens,
        cache_read_tokens=cache_read_tokens,
    )


# Rerank models are not priced per token. Bedrock bills one *search unit* per
# call of up to 100 documents (bedrock/latest/userguide/rerank-pricing).
# USD per search unit, eu-central-1, from the AWS Pricing API on 2026-12-05.
SEARCH_UNIT_PRICES: dict[str, float] = {
    "amazon.rerank-v1:0": 0.001,
    "cohere.rerank-v3-5:0": 0.002,
}


def rerank_cost_usd(model: str, search_units: int) -> float:
    try:
        return SEARCH_UNIT_PRICES[model] * search_units
    except KeyError as exc:
        raise UnknownModelError(
            f"No search-unit price for rerank model {model!r}. Add it to "
            f"SEARCH_UNIT_PRICES in telemetry/pricing.py rather than reporting zero."
        ) from exc
