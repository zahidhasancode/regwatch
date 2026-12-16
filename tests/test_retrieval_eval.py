"""The retrieval eval plumbing: metrics, label loading, per-variant reports.

The labelled tasks below are fixtures over the synthetic test corpus, written
to check the arithmetic. They are not golden-set entries and say nothing about
the real corpus.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from regwatch.corpus import Corpus, SearchHit
from regwatch.evals.harness import Task
from regwatch.evals.retrieval import (
    RetrievalTask,
    agent_queries,
    corpus_scope,
    format_table,
    load_retrieval_tasks,
    matches,
    recall_at_k,
    reciprocal_rank,
    run_retrieval_suite,
    run_variants,
    sample_queries,
    task_from_golden,
)
from regwatch.retrieval import build_retriever
from retrieval_fakes import FakeReranker, FakeVectorSearch, make_store

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _isolated(offline):
    pass


@pytest.fixture
def corpus(tmp_path) -> Corpus:
    return Corpus(store=make_store(tmp_path / "raw"))


def hit(doc_id: str, heading: str = "", index: int = 0) -> SearchHit:
    return SearchHit(doc_id, index, heading, "text", 1.0, "t", "2026-01-01", "eur-lex", "eng")


# ------------------------------------------------------------------ metrics


def test_a_bare_doc_id_matches_any_chunk_and_a_citation_only_its_article():
    assert matches(hit("32026R2593", "Article 2"), "32026R2593")
    assert matches(hit("32026R2593", "Article 2"), "32026r2593  article 2")
    assert not matches(hit("32026R2593", "Article 2"), "32026R2593 Article 1")
    assert not matches(hit("32026D2611"), "32026R2593")


def test_recall_at_k_is_the_share_of_expected_citations_in_the_top_k():
    hits = [hit("A", "Article 1"), hit("B", "Article 1"), hit("A", "Article 2")]
    expected = ["A Article 2", "B Article 1"]
    assert recall_at_k(hits, expected, 1) == 0.0
    assert recall_at_k(hits, expected, 2) == 0.5
    assert recall_at_k(hits, expected, 3) == 1.0


def test_two_chunks_of_one_article_count_once():
    hits = [hit("A", "Article 1", 0), hit("A", "Article 1", 1)]
    assert recall_at_k(hits, ["A Article 1", "A Article 2"], 2) == 0.5


def test_recall_is_undefined_without_labels():
    with pytest.raises(ValueError):
        recall_at_k([hit("A")], [], 5)


def test_reciprocal_rank_is_one_over_the_first_matching_rank():
    hits = [hit("X"), hit("Y"), hit("A", "Article 3")]
    assert reciprocal_rank(hits, ["A Article 3"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(hits, ["Z"]) == 0.0


# -------------------------------------------------------------------- tasks


def test_a_task_is_labelled_only_by_relevant_citations():
    unlabelled = task_from_golden(
        {"id": "t1", "input": {"document_id": "D1", "title": "A title"}, "expected": {}}
    )
    assert not unlabelled.labelled
    assert unlabelled.query == "A title"
    assert unlabelled.filters == {"doc_id": "D1"}, "defaults to the agent's own scope"

    labelled = task_from_golden(
        {
            "id": "t2",
            "input": {"query": "creosote", "retrieval_filters": {"language": "eng"}},
            "expected": {"relevant_citations": ["32026R2593 Article 1"]},
        }
    )
    assert labelled.labelled
    assert labelled.query == "creosote"
    assert labelled.filters == {"language": "eng"}


def test_the_current_golden_set_has_no_retrieval_labels():
    """Placeholders only, until the owner labels real entries in step 3."""
    tasks = load_retrieval_tasks(ROOT / "evals/golden/relevance.json")
    assert tasks
    assert not any(t.labelled for t in tasks)


def test_agent_queries_are_each_documents_title_scoped_to_it(corpus):
    tasks = agent_queries(corpus)
    assert {t.id for t in tasks} == {"32026R2593", "32026D2611", "BOE-A-2026-1"}
    creosote = next(t for t in tasks if t.id == "32026R2593")
    assert creosote.query == "Regulation on creosote"
    assert creosote.filters == {"doc_id": "32026R2593"}
    assert not creosote.labelled
    assert creosote.tags == ["eur-lex"]


def _tasks(source: str, n: int) -> list[RetrievalTask]:
    return [RetrievalTask(id=f"{source}-{i:03}", query="q", tags=[source]) for i in range(n)]


def test_a_sample_is_spread_across_sources_not_drawn_from_the_largest():
    tasks = _tasks("boe", 90) + _tasks("eur-lex", 10)
    picked = sample_queries(tasks, 10)
    assert len(picked) == 10
    assert sum(t.tags == ["eur-lex"] for t in picked) == 5
    assert len({t.id for t in picked}) == 10


def test_a_sample_is_reproducible_whatever_the_input_order():
    tasks = _tasks("boe", 40) + _tasks("eur-lex", 40)
    first = [t.id for t in sample_queries(tasks, 12, seed=3)]
    assert first == [t.id for t in sample_queries(list(reversed(tasks)), 12, seed=3)]
    assert first != [t.id for t in sample_queries(tasks, 12, seed=4)]


def test_a_small_source_gives_its_share_to_the_others():
    picked = sample_queries(_tasks("boe", 20) + _tasks("eur-lex", 2), 8)
    assert sum(t.tags == ["eur-lex"] for t in picked) == 2
    assert len(picked) == 8


def test_a_sample_larger_than_the_tasks_is_all_of_them():
    tasks = _tasks("boe", 3)
    assert sample_queries(tasks, 10) == tasks
    with pytest.raises(ValueError):
        sample_queries(tasks, -1)


# ------------------------------------------------------------------- suites

FIXTURE_TASKS = [
    RetrievalTask("f1", "creosote wood treatment", ["32026R2593 Article 1"]),
    RetrievalTask("f2", "inform data subjects automated processing", ["32026D2611 Article 2"]),
    RetrievalTask("f3", "responsables tratamiento interesados", ["BOE-A-2026-1"]),
    RetrievalTask("u1", "Regulation on creosote", filters={"doc_id": "32026R2593"}),
]


def test_suite_reports_recall_mrr_latency_and_cost_with_n(corpus):
    report = run_retrieval_suite(build_retriever("bm25", corpus), FIXTURE_TASKS, variant="bm25")
    assert report.n_queries == 4
    assert report.n_labelled == 3
    assert set(report.recall_at_k) == {1, 3, 5, 10}
    assert 0.0 <= report.mrr <= 1.0
    assert report.latency_p50_ms is not None and report.latency_p95_ms >= report.latency_p50_ms
    assert report.cost_total_usd == 0.0, "BM25 makes no paid call"

    d = report.to_dict()
    assert d["n_labelled"] == 3 and d["recall_at_k"]["5"] == report.recall_at_k[5]


# Every document in the test corpus has 3 chunks: Preamble, Article 1, Article 2.
SCOPED = RetrievalTask("s1", "creosote", ["32026R2593 Article 1"], filters={"doc_id": "32026R2593"})


class Reversed:
    """A ranking that ignores the query: every chunk in scope, last first. Like
    vector search, it always returns the whole document when k allows."""

    def __init__(self, corpus):
        self.corpus = corpus

    def search(self, query, limit=10, doc_id=None, **filters):
        chunks = list(reversed(self.corpus.articles(doc_id)))[:limit]
        return [
            SearchHit(doc_id, c["index"], c["heading"], c["text"], 1.0, "t", "", "eur-lex", "eng")
            for c in chunks
        ]


def test_a_short_document_gives_any_ranking_full_recall_unless_scoped(corpus):
    unscoped = run_retrieval_suite(Reversed(corpus), [SCOPED], variant="reversed")
    assert unscoped.recall_at_k[3] == 1.0, "3 chunks, k=3: every chunk comes back"

    scoped = run_retrieval_suite(
        Reversed(corpus), [SCOPED], variant="reversed", scope_size=corpus_scope(corpus)
    )
    assert scoped.recall_n_at_k == {1: 1, 3: 0, 5: 0, 10: 0}
    assert scoped.recall_at_k[3] is None and scoped.recall_at_k[10] is None
    assert scoped.recall_at_k[1] == 0.0, "Article 1 comes second: only k=1 sees it"
    assert scoped.mrr_n == 1 and scoped.n_labelled == 1


def test_a_task_counts_at_every_k_below_its_documents_chunk_count(corpus):
    report = run_retrieval_suite(
        build_retriever("bm25", corpus),
        [SCOPED, FIXTURE_TASKS[0]],
        variant="bm25",
        scope_size=corpus_scope(corpus),
    )
    # The unscoped fixture searches the whole corpus, so it counts at every k.
    assert report.recall_n_at_k == {1: 2, 3: 1, 5: 1, 10: 1}
    assert report.mrr_n == 2
    d = report.to_dict()
    assert d["recall_n_at_k"] == {"1": 2, "3": 1, "5": 1, "10": 1} and d["mrr_n"] == 2


def test_a_single_chunk_scope_counts_for_nothing_and_a_missing_document_apart(corpus):
    one_chunk = RetrievalTask("one", "q", ["X Article 1"], filters={"doc_id": "X"})
    missing = RetrievalTask("gone", "q", ["NOPE Article 1"], filters={"doc_id": "NOPE"})
    sizes = {"X": 1, "NOPE": 0}
    report = run_retrieval_suite(
        build_retriever("bm25", corpus),
        [one_chunk, missing],
        variant="bm25",
        scope_size=lambda t: sizes[t.filters["doc_id"]],
    )
    assert report.n_labelled == 2
    assert report.n_missing_document == 1
    assert report.recall_n_at_k == {1: 0, 3: 0, 5: 0, 10: 0}
    assert report.mrr is None and report.mrr_n == 0


def test_run_variants_scopes_by_the_corpus_and_the_table_shows_n_per_k(corpus):
    def make(name, corpus, strict):
        return build_retriever(name, corpus, strict=strict)

    [report] = run_variants(corpus, [SCOPED], ["bm25"], make=make)
    assert report.recall_n_at_k == {1: 1, 3: 0, 5: 0, 10: 0}
    table = format_table([report])
    assert "(n=1)" in table and "- (n=0)" in table


def test_with_no_labels_recall_and_mrr_are_absent_not_zero(corpus):
    report = run_retrieval_suite(
        build_retriever("bm25", corpus), agent_queries(corpus), variant="bm25"
    )
    assert report.n_queries == 3
    assert report.n_labelled == 0
    assert report.recall_at_k is None and report.mrr is None


def test_run_variants_reports_an_unloadable_variant_as_unavailable(corpus, tmp_path):
    def make(name, corpus, strict):
        return build_retriever(name, corpus, index_dir=tmp_path / "missing", strict=strict)

    reports = run_variants(corpus, FIXTURE_TASKS, ["bm25", "vector"], make=make)
    assert [r.status for r in reports] == ["ok", "unavailable"]
    assert "make index" in reports[1].reason
    assert reports[1].recall_at_k is None, "never BM25's numbers under the vector name"


def test_run_variants_measures_every_variant_with_fakes(corpus):
    def make(name, corpus, strict):
        return build_retriever(
            name,
            corpus,
            strict=strict,
            vector=FakeVectorSearch(corpus),
            reranker=FakeReranker(),
        )

    reports = run_variants(
        corpus, FIXTURE_TASKS, ["bm25", "vector", "hybrid", "hybrid+rerank"], make=make
    )
    assert [r.variant for r in reports] == ["bm25", "vector", "hybrid", "hybrid+rerank"]
    assert all(r.status == "ok" and r.n_labelled == 3 for r in reports)
    assert reports[3].config["rerank_model"] == "fake-rerank"
    assert "needs an agent that retrieves" in reports[0].end_to_end_note

    table = format_table(reports)
    assert "(n=3)" in table and "hybrid+rerank" in table


def test_run_variants_runs_the_agent_end_to_end_when_given_one(corpus):
    seen = []

    def agent_factory(retriever):
        def agent(task_input, rec):
            hits = retriever.search(task_input["title"], limit=3)
            seen.append(retriever.variant)
            return {"relevant": bool(hits)}

        return agent

    golden = [Task(id="g1", input={"title": "creosote"}, expected={"relevant": True})]
    reports = run_variants(
        corpus,
        FIXTURE_TASKS[:1],
        ["bm25"],
        make=lambda name, corpus, strict: build_retriever(name, corpus, strict=strict),
        agent_factory=agent_factory,
        agent_tasks=golden,
    )
    assert seen == ["bm25"]
    assert reports[0].end_to_end["n"] == 1
    assert reports[0].end_to_end["success_rate"] == 1.0


def test_the_script_writes_its_report_and_merges_it_into_latest(tmp_path):
    make_store(tmp_path / "raw")
    out = tmp_path / "reports"
    out.mkdir()
    (out / "latest.json").write_text(json.dumps({"reports": ["agent eval"]}), encoding="utf-8")

    env = {
        "PATH": "",
        "REGWATCH_INDEX_DIR": str(tmp_path / "no-index"),
        "AWS_CONFIG_FILE": str(tmp_path / "none"),
        "AWS_SHARED_CREDENTIALS_FILE": str(tmp_path / "none"),
    }
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/eval_retrieval.py"),
            "--raw",
            str(tmp_path / "raw"),
            "--variants",
            "bm25,vector",
            "--agent-queries",
            "--sample",
            "2",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "No retrieval labels yet" in proc.stderr

    latest = json.loads((out / "latest.json").read_text(encoding="utf-8"))
    assert latest["reports"] == ["agent eval"], "the agent eval's section is kept"
    variants = {v["variant"]: v for v in latest["retrieval"]["variants"]}
    assert variants["bm25"]["n_queries"] == 2, "two of the three agent queries"
    assert latest["retrieval"]["agent_queries_available"] == 3
    assert latest["retrieval"]["agent_query_sample"] == 2
    assert variants["bm25"]["recall_at_k"] is None
    assert variants["vector"]["status"] == "unavailable"
    assert latest["retrieval"]["labelled_tasks"] == 0
