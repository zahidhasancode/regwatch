"""The Bedrock side: an embedding model for the index, and a reranker.

Needs the `retrieval` extra. Both use the official LlamaIndex integrations,
`BedrockEmbedding` and `BedrockRerank`, which own the request formats, and hand
each one a boto3 client wrapped by `metering`. That is how token and
search-unit counts survive. The integrations accept an injected client, which
is also how the tests drive them with no network and no AWS account.

Clients are built with short timeouts and few retries. The integrations'
defaults (10 retries, 60 s timeouts) are right for a batch job and wrong for a
query path whose fallback is supposed to answer: a dead network would stall
every query for minutes before BM25 got its turn.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.embeddings.bedrock import BedrockEmbedding
from llama_index.postprocessor.bedrock_rerank import BedrockRerank

from ..corpus import SearchHit
from .metering import MeteredBedrockRuntime, MeteredRerankClient
from .settings import BedrockSettings
from .variants import chunk_key


def client_config(*, read_timeout: float = 20.0) -> Any:
    from botocore.config import Config

    return Config(
        connect_timeout=3,
        read_timeout=read_timeout,
        retries={"max_attempts": 3, "mode": "standard"},
    )


def _client(service: str, *, region: str, profile: str | None, read_timeout: float = 20.0) -> Any:
    import boto3

    session = boto3.Session(profile_name=profile) if profile else boto3.Session()
    return session.client(
        service, region_name=region, config=client_config(read_timeout=read_timeout)
    )


def make_embed_model(
    settings: BedrockSettings,
    *,
    model: str | None = None,
    dimensions: int | None = None,
    client: Any = None,
    budget_usd: float | None = None,
) -> tuple[BedrockEmbedding, MeteredBedrockRuntime]:
    """A LlamaIndex embedding model on Titan, and the meter counting its tokens.

    `model` and `dimensions` default to the settings; a loaded index passes the
    ones it was built with, since a query embedded by a different model is
    compared against vectors it has nothing in common with. `budget_usd` stops
    the calls once that much has been spent (see `MeteredBedrockRuntime`).
    """
    raw = client or _client(
        "bedrock-runtime", region=settings.embed_region, profile=settings.profile
    )
    metered = MeteredBedrockRuntime(raw, budget_usd=budget_usd)
    embed = BedrockEmbedding(
        model_name=model or settings.embed_model,
        client=metered,
        # Titan v2 accepts 1024, 512 or 256 dimensions; normalised vectors make
        # LlamaIndex's dot-product similarity a cosine.
        additional_kwargs={"dimensions": dimensions or settings.dimensions, "normalize": True},
    )
    return embed, metered


class BedrockReranker:
    """A cross-encoder over (query, chunk) pairs, via the Bedrock Rerank API."""

    def __init__(self, settings: BedrockSettings, *, client: Any = None):
        raw = client or _client(
            "bedrock-agent-runtime", region=settings.rerank_region, profile=settings.profile
        )
        self.client = MeteredRerankClient(raw)
        self.model = settings.rerank_model
        self._post = BedrockRerank(
            rerank_model_name=settings.rerank_model,
            region_name=settings.rerank_region,
            client=self.client,
        )

    def rerank(self, query: str, hits: list[SearchHit], *, top_n: int) -> list[SearchHit]:
        if not hits:
            return []
        nodes = [
            NodeWithScore(
                node=TextNode(id_=chunk_key(h), text=h.text, metadata={"title": h.title}),
                score=h.score,
            )
            for h in hits
        ]
        self._post.top_n = min(top_n, len(hits))
        ranked = self._post.postprocess_nodes(nodes, query_str=query)
        by_key = {chunk_key(h): h for h in hits}
        return [replace(by_key[n.node.node_id], score=float(n.score or 0.0)) for n in ranked]
