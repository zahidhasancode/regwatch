"""Retrieval variants over the corpus, switchable, with BM25 as default and fallback.

    from regwatch.retrieval import build_retriever

    retriever = build_retriever("hybrid+rerank", Corpus(store=RawStore("raw")))
    hits = retriever.search("creosote wood treatment", limit=5)

The variant comes from the argument, else `REGWATCH_RETRIEVAL`, else `bm25`.
BM25 needs nothing beyond the core install. The other three need the
`retrieval` extra, a built index (`make index`) and AWS credentials; when any
of those is missing they still answer, with BM25, and say why in
`last_fallbacks` and in the log. See `variants` for the fallback rules.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ..corpus import Corpus
from .settings import (
    BedrockSettings,
    index_dir_from_env,
    normalise_variant,
    variant_from_env,
)
from .variants import (
    BM25,
    HYBRID,
    HYBRID_RERANK,
    VARIANTS,
    VECTOR,
    BM25Retriever,
    HybridRetriever,
    Reranker,
    RerankRetriever,
    RetrievalUnavailable,
    Retriever,
    VectorRetriever,
    VectorSearch,
    chunk_key,
)

log = logging.getLogger(__name__)

EXTRA_HINT = "pip install -e '.[retrieval]'"

__all__ = [
    "BM25",
    "VECTOR",
    "HYBRID",
    "HYBRID_RERANK",
    "VARIANTS",
    "BedrockSettings",
    "Retriever",
    "BM25Retriever",
    "VectorRetriever",
    "HybridRetriever",
    "RerankRetriever",
    "RetrievalUnavailable",
    "VectorSearch",
    "Reranker",
    "build_retriever",
    "chunk_key",
    "normalise_variant",
    "variant_from_env",
]


def load_vector(
    index_dir: str | Path, corpus: Corpus, settings: BedrockSettings, *, client: Any = None
) -> VectorSearch:
    """The persisted index, or `RetrievalUnavailable` saying what is missing."""
    if not (Path(index_dir) / "manifest.json").exists():
        raise RetrievalUnavailable(f"no vector index at {index_dir}/ (build one with `make index`)")
    try:
        from .index import load_vector_search
    except ImportError as exc:
        raise RetrievalUnavailable(f"the retrieval extra is not installed: {EXTRA_HINT}") from exc
    try:
        return load_vector_search(index_dir, corpus=corpus, settings=settings, client=client)
    except Exception as exc:  # noqa: BLE001 — a broken index is a fallback, not a crash
        raise RetrievalUnavailable(
            f"could not load the index at {index_dir}/: {type(exc).__name__}: {exc}"
        ) from exc


def load_reranker(settings: BedrockSettings, *, client: Any = None) -> Reranker:
    try:
        from .bedrock import BedrockReranker
    except ImportError as exc:
        raise RetrievalUnavailable(f"the retrieval extra is not installed: {EXTRA_HINT}") from exc
    try:
        return BedrockReranker(settings, client=client)
    except Exception as exc:  # noqa: BLE001 — e.g. no region or profile configured
        raise RetrievalUnavailable(
            f"could not create the reranker: {type(exc).__name__}: {exc}"
        ) from exc


def build_retriever(
    variant: str | None,
    corpus: Corpus,
    *,
    index_dir: str | Path | None = None,
    settings: BedrockSettings | None = None,
    strict: bool = False,
    vector: VectorSearch | None = None,
    reranker: Reranker | None = None,
) -> Retriever:
    """The named variant over `corpus`.

    `vector` and `reranker` may be passed in (tests do); otherwise they are
    loaded from `index_dir` and `settings`. A component that cannot be loaded
    makes the variant fall back, or raise if `strict`.
    """
    name = normalise_variant(variant) if variant else variant_from_env()
    if name == BM25:
        return BM25Retriever(corpus)

    settings = settings or BedrockSettings.from_env()
    index_dir = index_dir or index_dir_from_env()

    unavailable = None
    if vector is None:
        try:
            vector = load_vector(index_dir, corpus, settings)
        except RetrievalUnavailable as exc:
            if strict:
                raise
            unavailable = str(exc)
            log.warning("%s: answering with BM25: %s", name, unavailable)

    if name == VECTOR:
        return VectorRetriever(corpus, vector, unavailable=unavailable, strict=strict)
    if name == HYBRID:
        return HybridRetriever(corpus, vector, unavailable=unavailable, strict=strict)

    rerank_unavailable = None
    if reranker is None:
        try:
            reranker = load_reranker(settings)
        except RetrievalUnavailable as exc:
            if strict:
                raise
            rerank_unavailable = str(exc)
            log.warning("%s: answering without reranking: %s", name, rerank_unavailable)
    return RerankRetriever(
        corpus,
        vector,
        reranker,
        unavailable=unavailable,
        rerank_unavailable=rerank_unavailable,
        strict=strict,
    )
