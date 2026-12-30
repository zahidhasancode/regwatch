"""The four variants and their fallbacks, with fake components: these run in
the core CI job, without the retrieval extra, an index, AWS or a network."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from regwatch.agent.graph import build_agent
from regwatch.agent.llm import ScriptedLLM
from regwatch.corpus import Corpus
from regwatch.mcp.server import build_server
from regwatch.retrieval import (
    VARIANTS,
    BM25Retriever,
    HybridRetriever,
    RerankRetriever,
    RetrievalUnavailable,
    VectorRetriever,
    build_retriever,
    chunk_key,
    normalise_variant,
)
from regwatch.retrieval.fusion import reciprocal_rank_fusion
from regwatch.telemetry import MemorySink, Recorder
from retrieval_fakes import FakeReranker, FakeVectorSearch, make_store


@pytest.fixture(autouse=True)
def _isolated(offline):
    """Every test here runs with the network and real AWS credentials removed."""


@pytest.fixture
def corpus(tmp_path) -> Corpus:
    return Corpus(store=make_store(tmp_path / "raw"))


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


# ---------------------------------------------------------------- the switch


def test_the_four_variants_exist_and_bm25_is_the_default(corpus):
    assert VARIANTS == ("bm25", "vector", "hybrid", "hybrid+rerank")
    assert isinstance(build_retriever(None, corpus), BM25Retriever)


def test_the_environment_picks_the_variant(corpus, monkeypatch):
    monkeypatch.setenv("REGWATCH_RETRIEVAL", "hybrid")
    assert isinstance(build_retriever(None, corpus), HybridRetriever)


@pytest.mark.parametrize("spelling", ["hybrid+rerank", "hybrid-rerank", "HYBRID_RERANK", "rerank"])
def test_rerank_variant_spellings(spelling):
    assert normalise_variant(spelling) == "hybrid+rerank"


def test_an_unknown_variant_is_an_error_not_a_silent_default(corpus):
    with pytest.raises(ValueError, match="Choose one of"):
        build_retriever("semantic", corpus)


@pytest.mark.parametrize(
    "query,kwargs",
    [
        ("creosote wood treatment", {}),
        ("artificial intelligence providers", {"limit": 2}),
        ("datos personales", {"language": "spa"}),
        ("Article", {"doc_id": "32026D2611", "limit": 10}),
        ("regulation", {"since": "2026-11-01", "until": "2026-11-30"}),
    ],
)
def test_bm25_variant_is_exactly_corpus_search(corpus, query, kwargs):
    retriever = build_retriever("bm25", corpus)
    assert retriever.search(query, **kwargs) == corpus.search(query, **kwargs)


def test_read_methods_are_the_corpus_own(corpus):
    retriever = build_retriever("hybrid", corpus, vector=FakeVectorSearch(corpus))
    assert retriever.documents(limit=5) == corpus.documents(limit=5)
    assert retriever.get("32026R2593") == corpus.get("32026R2593")
    assert retriever.articles("BOE-A-2026-1") == corpus.articles("BOE-A-2026-1")
    assert retriever.article("32026R2593", "Article 1") == corpus.article("32026R2593", "Article 1")
    stats = retriever.stats()
    assert stats["chunks"] == corpus.stats()["chunks"]
    assert stats["retrieval"]["variant"] == "hybrid"


# ------------------------------------------------------------------ variants


def test_vector_variant_returns_the_vector_ranking_with_filters(corpus):
    vector = FakeVectorSearch(corpus)
    retriever = VectorRetriever(corpus, vector)
    hits = retriever.search("inform data subjects", limit=3, language="eng")
    assert hits and all(h.language == "eng" for h in hits)
    assert vector.calls == 1
    assert retriever.last_fallbacks == []


def test_hybrid_ranks_a_chunk_both_sides_found_above_one_side_alone(corpus):
    retriever = HybridRetriever(corpus, FakeVectorSearch(corpus))
    hits = retriever.search("creosote treatment of wood", limit=5)
    top = hits[0]
    assert top.doc_id == "32026R2593"
    keys = [chunk_key(h) for h in hits]
    assert len(keys) == len(set(keys)), "a chunk found by both sides appears once"
    assert hits == sorted(hits, key=lambda h: h.score, reverse=True)


def test_hybrid_is_the_reciprocal_rank_fusion_of_both_rankings(corpus):
    vector = FakeVectorSearch(corpus)
    lexical = [chunk_key(h) for h in corpus.search("shall", limit=20)]
    semantic = [chunk_key(h) for h in vector.search("shall", limit=20)]
    expected = [key for key, _ in reciprocal_rank_fusion([lexical, semantic])][:4]
    # The query is chosen so the two sides disagree: fusion is then
    # distinguishable from either side alone.
    assert expected not in (lexical[:4], semantic[:4])

    hits = HybridRetriever(corpus, vector).search("shall", limit=4)
    assert [chunk_key(h) for h in hits] == expected


def test_hybrid_keeps_article_level_citations(corpus):
    hits = HybridRetriever(corpus, FakeVectorSearch(corpus)).search("Objeto responsables", limit=3)
    assert any(h.citation().startswith("BOE-A-2026-1 Artículo 1") for h in hits)


def test_rerank_reorders_the_fused_candidates(corpus):
    reranker = FakeReranker()
    retriever = RerankRetriever(corpus, FakeVectorSearch(corpus), reranker, rerank_pool=4)
    fused = HybridRetriever(corpus, FakeVectorSearch(corpus)).search("shall", limit=4)
    hits = retriever.search("shall", limit=2)

    query, candidates, top_n = reranker.calls[0]
    assert query == "shall"
    assert [chunk_key(h) for h in candidates] == [chunk_key(h) for h in fused]
    assert top_n == 2
    assert [chunk_key(h) for h in hits] == [chunk_key(h) for h in reversed(fused)][:2]


def test_rerank_skips_the_paid_call_when_there_is_nothing_to_reorder(corpus):
    reranker = FakeReranker()
    retriever = RerankRetriever(corpus, FakeVectorSearch(corpus), reranker)
    retriever.search("Objeto", limit=5, doc_id="BOE-A-2026-1", language="eng")
    assert reranker.calls == []


# ------------------------------------------------------------------ fallback


@pytest.mark.parametrize("variant", ["vector", "hybrid", "hybrid+rerank"])
def test_without_an_index_every_variant_answers_with_bm25(corpus, tmp_path, variant):
    retriever = build_retriever(variant, corpus, index_dir=tmp_path / "missing")
    query = "creosote wood treatment"
    assert retriever.search(query, limit=3) == corpus.search(query, limit=3)
    assert "make index" in retriever.last_fallbacks[0]


def test_a_failing_vector_call_falls_back_and_is_not_retried_until_cooldown(corpus):
    clock = Clock()
    vector = FakeVectorSearch(corpus, fail=ConnectionError("no route to bedrock"))
    retriever = HybridRetriever(corpus, vector, cooldown_s=60, clock=clock)

    query = "artificial intelligence"
    assert retriever.search(query, limit=3) == corpus.search(query, limit=3)
    assert "ConnectionError: no route to bedrock" in retriever.last_fallbacks[0]
    assert vector.calls == 1

    retriever.search(query, limit=3)
    assert vector.calls == 1, "a dead dependency costs one timeout, not one per query"
    assert "skipped after recent failure" in retriever.last_fallbacks[0]

    clock.now += 61
    vector.fail = None
    retriever.search(query, limit=3)
    assert vector.calls == 2
    assert retriever.last_fallbacks == []
    assert retriever.fallbacks == 2


def test_a_failing_reranker_degrades_to_hybrid_order_not_to_bm25(corpus):
    vector = FakeVectorSearch(corpus)
    hybrid = HybridRetriever(corpus, vector).search("shall", limit=3)
    retriever = RerankRetriever(corpus, vector, FakeReranker(fail=TimeoutError("read timeout")))
    hits = retriever.search("shall", limit=3)
    assert [chunk_key(h) for h in hits] == [chunk_key(h) for h in hybrid]
    assert retriever.last_fallbacks == ["rerank: TimeoutError: read timeout"]


def test_with_the_vector_side_down_rerank_is_not_called(corpus):
    """BM25 + rerank would be a fifth, unmeasured variant, and a paid one."""
    reranker = FakeReranker()
    vector = FakeVectorSearch(corpus, fail=ConnectionError("down"))
    retriever = RerankRetriever(corpus, vector, reranker)
    assert retriever.search("shall", limit=3) == corpus.search("shall", limit=3)
    assert reranker.calls == []


def test_a_fallback_is_recorded_in_the_active_run(corpus):
    sink = MemorySink()
    rec = Recorder(sink)
    retriever = HybridRetriever(corpus, FakeVectorSearch(corpus, fail=ConnectionError("x")))
    with rec.run("doc-1"):
        retriever.search("shall", limit=2)
    step = next(s for s in sink.runs[0].steps if s.name == "retrieve:fallback")
    assert step.meta["variant"] == "hybrid"
    assert step.meta["side"] == "vector"
    assert step.cost_usd == 0


# -------------------------------------------------------------------- strict


def test_strict_refuses_to_answer_without_an_index(corpus, tmp_path):
    with pytest.raises(RetrievalUnavailable, match="no vector index"):
        build_retriever("vector", corpus, index_dir=tmp_path / "missing", strict=True)


def test_strict_raises_on_a_failed_call_instead_of_answering_as_bm25(corpus):
    vector = FakeVectorSearch(corpus, fail=ConnectionError("down"))
    retriever = HybridRetriever(corpus, vector, strict=True)
    with pytest.raises(RetrievalUnavailable, match="ConnectionError"):
        retriever.search("shall", limit=3)


def test_strict_rerank_variant_needs_a_reranker(corpus):
    with pytest.raises(RetrievalUnavailable, match="no reranker"):
        RerankRetriever(corpus, FakeVectorSearch(corpus), None, strict=True)


# --------------------------------------------------------------- consumers


def test_the_agent_retrieves_through_any_variant(corpus):
    """The agent takes a variant where it takes a Corpus, with no change."""
    replies = [
        json.dumps({"maybe_relevant": True, "why": "AI providers"}),
        json.dumps({"relevant": True, "why": "It is a provider.", "confidence": "high"}),
        json.dumps({"brief": "Keep documentation [32026D2611].", "citations": ["32026D2611"]}),
    ]
    sink = MemorySink()
    retriever = RerankRetriever(corpus, FakeVectorSearch(corpus), FakeReranker())
    agent = build_agent(llm=ScriptedLLM(replies=replies), corpus=retriever, recorder=Recorder(sink))
    doc = {
        "document_id": "32026D2611",
        "title": "Decision on artificial intelligence systems",
        "published": "2026-11-26",
    }
    agent.run(doc, {"sector": "software"}, thread_id="variant-1")
    retrieve = next(s for s in sink.runs[0].steps if s.name == "retrieve")
    assert retrieve.meta["hits"] >= 1


@pytest.mark.asyncio
async def test_the_mcp_server_still_answers_when_the_variant_cannot_load(tmp_path):
    make_store(tmp_path / "raw")
    server = build_server(raw=str(tmp_path / "raw"), retrieval="vector")
    result = await server.call_tool("search_regulations", {"query": "creosote"})
    payload = json.loads("".join(getattr(b, "text", "") for b in result.content))
    assert payload["hits"] >= 1
    assert payload["results"][0]["doc_id"] == "32026R2593"
    assert "make index" in payload["retrieval_fallback"][0]


def test_run_agent_takes_a_variant_and_falls_back_without_an_index(tmp_path):
    """`scripts/run_agent.py --retrieval` with the mock model: no key, no AWS."""
    make_store(tmp_path / "raw")
    root = Path(__file__).resolve().parents[1]
    env = {
        "PATH": "",
        "REGWATCH_INDEX_DIR": str(tmp_path / "no-index"),
        "AWS_CONFIG_FILE": str(tmp_path / "none"),
        "AWS_SHARED_CREDENTIALS_FILE": str(tmp_path / "none"),
    }
    proc = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/run_agent.py"),
            "--mock",
            "--local",
            "--raw",
            str(tmp_path / "raw"),
            "--approvals",
            str(tmp_path / "approvals"),
            "--runs",
            str(tmp_path / "runs.jsonl"),
            "--decisions",
            str(tmp_path / "decisions.jsonl"),
            "--limit",
            "1",
            "--retrieval",
            "hybrid",
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=root,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Retrieval: hybrid (answering with BM25: no vector index" in proc.stdout
    assert (tmp_path / "decisions.jsonl").read_text(encoding="utf-8").strip()
