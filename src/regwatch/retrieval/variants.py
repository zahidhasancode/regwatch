"""The four retrieval variants, each a drop-in for `Corpus`.

    bm25            `Corpus.search`, unchanged: the default, and the fallback
    vector          embeddings only (LlamaIndex index, Bedrock Titan)
    hybrid          BM25 and vector, fused by reciprocal rank
    hybrid+rerank   hybrid, then a cross-encoder reorders the top candidates

`search()` takes the same arguments as `Corpus.search` and returns the same
`SearchHit`s, and the read methods (`get`, `articles`, ...) are the corpus's
own. The agent and the MCP server use a variant without knowing which it is.

**Fallback.** Embeddings and reranking are calls to a paid service, and either
can fail: no index built yet, the extra not installed, no credentials,
throttling, no network. When the vector side fails, the variant answers with
BM25. When only the reranker fails, `hybrid+rerank` answers in hybrid order.
Each failure is logged with its cause and listed in `last_fallbacks`. The
failing side is then skipped for `cooldown_s`, so a dead network costs one
timeout rather than one per query.

`strict=True` turns every fallback into `RetrievalUnavailable`. The eval uses
it: a variant that had quietly answered with BM25 would report BM25's numbers
under the wrong name.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import date
from typing import Any, Protocol

from ..corpus import Corpus, SearchHit
from ..telemetry import Recorder, StepKind
from .fusion import RRF_K, reciprocal_rank_fusion
from .metering import run_is_active

log = logging.getLogger(__name__)

BM25 = "bm25"
VECTOR = "vector"
HYBRID = "hybrid"
HYBRID_RERANK = "hybrid+rerank"
VARIANTS = (BM25, VECTOR, HYBRID, HYBRID_RERANK)

# How many candidates each side contributes before fusion, and how many fused
# candidates the reranker sees. 20 article chunks is one rerank search unit.
DEFAULT_POOL = 20
DEFAULT_COOLDOWN_S = 60.0


class RetrievalUnavailable(RuntimeError):
    """A variant could not answer as itself. Raised only in strict mode, or by
    the loaders, which `build_retriever` turns into a fallback."""


class VectorSearch(Protocol):
    """Nearest-neighbour search over the same chunks BM25 indexes."""

    model: str

    def search(
        self,
        query: str,
        *,
        limit: int,
        since: str | None = None,
        until: str | None = None,
        language: str | None = None,
        doc_id: str | None = None,
    ) -> list[SearchHit]: ...

    def stats(self) -> dict[str, Any]: ...


class Reranker(Protocol):
    model: str

    def rerank(self, query: str, hits: list[SearchHit], *, top_n: int) -> list[SearchHit]: ...


def chunk_key(hit: SearchHit) -> str:
    """The id a chunk has in both BM25 and the vector index: what fusion joins on."""
    return f"{hit.doc_id}#{hit.chunk_index}"


def _iso(value: date | str | None) -> str | None:
    return value.isoformat() if isinstance(value, date) else value


class _Breaker:
    """Skips a failing dependency for a while instead of paying its timeout per query."""

    def __init__(self, cooldown_s: float, clock: Callable[[], float]):
        self.cooldown_s = cooldown_s
        self.clock = clock
        self.reason: str | None = None
        self._open_until = 0.0

    def is_open(self) -> bool:
        return self.clock() < self._open_until

    def trip(self, reason: str) -> None:
        self.reason = reason
        self._open_until = self.clock() + self.cooldown_s


def _note_fallback(variant: str, side: str, reason: str) -> None:
    """Record a fallback in the active run, if any, as a zero-cost step."""
    if not run_is_active():
        return
    with Recorder().step("retrieve:fallback", StepKind.RETRIEVAL) as step:
        step.note(variant=variant, side=side, reason=reason)


class Retriever:
    """Corpus-compatible search, plus the corpus's own read methods."""

    variant = BM25

    def __init__(self, corpus: Corpus):
        self.corpus = corpus
        self.last_fallbacks: list[str] = []
        self.fallbacks = 0

    # ---------------------------------------------------------------- search

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        since: date | str | None = None,
        until: date | str | None = None,
        language: str | None = None,
        doc_id: str | None = None,
    ) -> list[SearchHit]:
        self.last_fallbacks = []
        if not query.strip() or limit <= 0:
            return []
        filters = {
            "since": _iso(since),
            "until": _iso(until),
            "language": language,
            "doc_id": doc_id,
        }
        return self._search(query, limit=limit, **filters)

    def _search(self, query: str, *, limit: int, **filters: Any) -> list[SearchHit]:
        return self._bm25(query, limit=limit, **filters)

    def _bm25(self, query: str, *, limit: int, **filters: Any) -> list[SearchHit]:
        return self.corpus.search(query, limit=limit, **filters)

    # ------------------------------------------------- read side: the corpus

    def documents(self, **kwargs: Any) -> list[dict[str, Any]]:
        return self.corpus.documents(**kwargs)

    def get(self, doc_id: str) -> dict[str, Any] | None:
        return self.corpus.get(doc_id)

    def articles(self, doc_id: str) -> list[dict[str, Any]]:
        return self.corpus.articles(doc_id)

    def article(self, doc_id: str, heading: str) -> dict[str, Any] | None:
        return self.corpus.article(doc_id, heading)

    def refresh(self) -> None:
        self.corpus.refresh()

    def stats(self) -> dict[str, Any]:
        return {**self.corpus.stats(), "retrieval": self.describe()}

    def describe(self) -> dict[str, Any]:
        return {"variant": self.variant}


class BM25Retriever(Retriever):
    """Today's retrieval, exactly: every call is `Corpus.search`."""


class VectorRetriever(Retriever):
    variant = VECTOR

    def __init__(
        self,
        corpus: Corpus,
        vector: VectorSearch | None,
        *,
        unavailable: str | None = None,
        strict: bool = False,
        cooldown_s: float = DEFAULT_COOLDOWN_S,
        clock: Callable[[], float] = time.monotonic,
    ):
        super().__init__(corpus)
        self.vector = vector
        self.unavailable = unavailable or (None if vector else "no vector index loaded")
        self.strict = strict
        self._vector_breaker = _Breaker(cooldown_s, clock)
        if self.unavailable and strict:
            raise RetrievalUnavailable(f"{self.variant}: {self.unavailable}")

    def _fallback(self, side: str, reason: str) -> None:
        if self.strict:
            raise RetrievalUnavailable(f"{self.variant}: {side} unavailable: {reason}")
        self.fallbacks += 1
        self.last_fallbacks.append(f"{side}: {reason}")
        _note_fallback(self.variant, side, reason)
        return None

    def _guarded(self, side: str, breaker: _Breaker, call: Callable[[], Any]) -> Any:
        """Run one call to a paid dependency; on failure, trip and fall back."""
        if breaker.is_open():
            log.debug("%s: %s skipped after %s", self.variant, side, breaker.reason)
            return self._fallback(side, f"skipped after recent failure ({breaker.reason})")
        try:
            return call()
        except RetrievalUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 — any failure of the paid side falls back
            reason = f"{type(exc).__name__}: {exc}"
            breaker.trip(reason)
            log.warning(
                "%s: %s failed, falling back for %.0fs: %s",
                self.variant,
                side,
                breaker.cooldown_s,
                reason,
            )
            return self._fallback(side, reason)

    def _vector_search(self, query: str, *, limit: int, **filters: Any) -> list[SearchHit] | None:
        """Vector hits, or None when the vector side is unavailable."""
        if self.vector is None:
            return self._fallback("vector", self.unavailable or "no vector index")
        vector = self.vector
        return self._guarded(
            "vector",
            self._vector_breaker,
            lambda: vector.search(query, limit=limit, **filters),
        )

    def _search(self, query: str, *, limit: int, **filters: Any) -> list[SearchHit]:
        hits = self._vector_search(query, limit=limit, **filters)
        if hits is None:
            return self._bm25(query, limit=limit, **filters)
        return hits

    def stats(self) -> dict[str, Any]:
        out = super().stats()
        if self.vector is not None:
            out["vector_index"] = self.vector.stats()
        return out

    def describe(self) -> dict[str, Any]:
        out: dict[str, Any] = {"variant": self.variant}
        if self.vector is not None:
            out["embed_model"] = self.vector.model
        if self.unavailable:
            out["unavailable"] = self.unavailable
        return out


class HybridRetriever(VectorRetriever):
    variant = HYBRID

    def __init__(
        self,
        corpus: Corpus,
        vector: VectorSearch | None,
        *,
        pool: int = DEFAULT_POOL,
        rrf_k: int = RRF_K,
        **kwargs: Any,
    ):
        super().__init__(corpus, vector, **kwargs)
        self.pool = pool
        self.rrf_k = rrf_k

    def _fused(self, query: str, *, limit: int, **filters: Any) -> tuple[list[SearchHit], bool]:
        """The fused ranking, and whether the vector side took part. Without it
        the BM25 ranking is returned as is."""
        depth = max(self.pool, limit)
        lexical = self._bm25(query, limit=depth, **filters)
        semantic = self._vector_search(query, limit=depth, **filters)
        if semantic is None:
            return lexical[:limit], False

        # Both sides chunk identically, so a key names the same text in each.
        # The BM25 hit is kept when both have it: the corpus is the live store.
        by_key = {chunk_key(h): h for h in semantic}
        by_key.update({chunk_key(h): h for h in lexical})
        fused = reciprocal_rank_fusion(
            [[chunk_key(h) for h in lexical], [chunk_key(h) for h in semantic]], k=self.rrf_k
        )
        return [replace(by_key[key], score=score) for key, score in fused[:limit]], True

    def _search(self, query: str, *, limit: int, **filters: Any) -> list[SearchHit]:
        return self._fused(query, limit=limit, **filters)[0]

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "pool": self.pool, "rrf_k": self.rrf_k}


class RerankRetriever(HybridRetriever):
    variant = HYBRID_RERANK

    def __init__(
        self,
        corpus: Corpus,
        vector: VectorSearch | None,
        reranker: Reranker | None,
        *,
        rerank_unavailable: str | None = None,
        rerank_pool: int = DEFAULT_POOL,
        strict: bool = False,
        cooldown_s: float = DEFAULT_COOLDOWN_S,
        clock: Callable[[], float] = time.monotonic,
        **kwargs: Any,
    ):
        super().__init__(
            corpus, vector, strict=strict, cooldown_s=cooldown_s, clock=clock, **kwargs
        )
        self.reranker = reranker
        self.rerank_unavailable = rerank_unavailable or (None if reranker else "no reranker")
        self.rerank_pool = rerank_pool
        self._rerank_breaker = _Breaker(cooldown_s, clock)
        if self.rerank_unavailable and strict:
            raise RetrievalUnavailable(f"{self.variant}: {self.rerank_unavailable}")

    def _search(self, query: str, *, limit: int, **filters: Any) -> list[SearchHit]:
        candidates, fused = self._fused(query, limit=max(self.rerank_pool, limit), **filters)
        if not fused or len(candidates) <= 1:
            # Without the vector side this is BM25, not a fifth variant
            # (BM25 + rerank) that nobody measured; and one candidate has
            # nothing to reorder. Either way there is nothing to pay for.
            return candidates[:limit]

        if self.reranker is None:
            self._fallback("rerank", self.rerank_unavailable or "no reranker")
            return candidates[:limit]
        reranker = self.reranker
        reranked = self._guarded(
            "rerank",
            self._rerank_breaker,
            lambda: reranker.rerank(query, candidates, top_n=limit),
        )
        return candidates[:limit] if reranked is None else reranked[:limit]

    def describe(self) -> dict[str, Any]:
        out = {**super().describe(), "rerank_pool": self.rerank_pool}
        if self.reranker is not None:
            out["rerank_model"] = self.reranker.model
        if self.rerank_unavailable:
            out["rerank_unavailable"] = self.rerank_unavailable
        return out
