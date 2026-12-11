"""Which models, where, and which variant: read from the environment.

Kept free of any optional import so the default (BM25) path can read it.

Model choices, checked against the account on 2026-12-05:

* Embeddings: `amazon.titan-embed-text-v2:0` in eu-south-2, where the stack
  lives. On-demand there, multilingual (the corpus is English and Spanish), and
  $0.021 per 1M input tokens. `cohere.embed-v4:0` is reachable only through a
  cross-region inference profile and costs more; it is the candidate if Titan
  loses on Spanish, which is a measurement, not a guess.
* Reranking: Bedrock offers rerank models only in eu-central-1 among EU
  regions. `amazon.rerank-v1:0` is enabled on the account. `cohere.rerank-v3-5:0`
  is authorised but its Marketplace agreement has not been accepted, so it is
  one setting away (`REGWATCH_RERANK_MODEL`) once the owner accepts it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from .variants import BM25, HYBRID_RERANK, VARIANTS

ENV_VARIANT = "REGWATCH_RETRIEVAL"
ENV_INDEX_DIR = "REGWATCH_INDEX_DIR"
DEFAULT_INDEX_DIR = "index"

# Accepted spellings for the CLI and Make, where "+" can be awkward.
_ALIASES = {"hybrid-rerank": HYBRID_RERANK, "hybrid_rerank": HYBRID_RERANK, "rerank": HYBRID_RERANK}


def normalise_variant(name: str | None) -> str:
    variant = (name or BM25).strip().lower()
    variant = _ALIASES.get(variant, variant)
    if variant not in VARIANTS:
        choices = ", ".join(VARIANTS)
        raise ValueError(f"Unknown retrieval variant {name!r}. Choose one of: {choices}")
    return variant


def variant_from_env() -> str:
    return normalise_variant(os.environ.get(ENV_VARIANT))


def index_dir_from_env() -> str:
    return os.environ.get(ENV_INDEX_DIR) or DEFAULT_INDEX_DIR


@dataclass(frozen=True)
class BedrockSettings:
    """Where the paid calls go. `profile=None` uses the default credential chain,
    which honours `AWS_PROFILE`."""

    profile: str | None = None
    embed_model: str = "amazon.titan-embed-text-v2:0"
    embed_region: str = "eu-south-2"
    dimensions: int = 1024
    rerank_model: str = "amazon.rerank-v1:0"
    rerank_region: str = "eu-central-1"

    @classmethod
    def from_env(cls) -> BedrockSettings:
        default = cls()
        env = os.environ.get
        return cls(
            profile=env("REGWATCH_AWS_PROFILE") or None,
            embed_model=env("REGWATCH_EMBED_MODEL") or default.embed_model,
            embed_region=env("REGWATCH_EMBED_REGION") or default.embed_region,
            dimensions=int(env("REGWATCH_EMBED_DIMENSIONS") or default.dimensions),
            rerank_model=env("REGWATCH_RERANK_MODEL") or default.rerank_model,
            rerank_region=env("REGWATCH_RERANK_REGION") or default.rerank_region,
        )
