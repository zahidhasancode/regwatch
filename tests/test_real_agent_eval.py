"""The real agent wired into the eval harness, driven by a scripted model."""

from __future__ import annotations

import argparse
import importlib.util
import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from regwatch.agent.llm import ScriptedLLM
from regwatch.corpus import Corpus
from regwatch.evals import real_agent
from regwatch.evals.graders import relevance_decision
from regwatch.evals.harness import Task, run_suite
from regwatch.evals.mock_agent import make_mock_agent, truth_from
from regwatch.evals.real_agent import (
    VARIANTS,
    CappedLLM,
    GraphAgent,
    SpendCapReached,
    default_variants,
    to_result,
    variant_config,
)
from regwatch.sources.base import DocumentRef, FetchedDocument, RawStore

COMPANY = {"sector": "legal technology", "relevant_when": ["residence permits"]}
HTML = b"""<html><body><p>Decision on residence permits.</p>
<p>Article 1</p><p>Applicants shall file renewals online.</p></body></html>"""


def j(**kw) -> str:
    return json.dumps(kw)


@pytest.fixture
def corpus(tmp_path) -> Corpus:
    store = RawStore(tmp_path)
    ref = DocumentRef("eur-lex", "32026D0001", "Residence permits", date(2026, 12, 1), "eng", "u")
    store.put(FetchedDocument(ref, HTML, "text/html"))
    return Corpus(store=store)


def task(relevant: bool) -> Task:
    return Task(
        id="eur-lex-32026D0001",
        input={
            "document_id": "32026D0001",
            "title": "Residence permits",
            "published": "2026-12-01",
            "company": COMPANY,
        },
        expected={"relevant": relevant, **({"must_cite": "32026D0001"} if relevant else {})},
        grader={"all_of": ["relevance_decision", "cites_sources"]}
        if relevant
        else "relevance_decision",
    )


def test_every_plan_variant_has_a_config():
    assert set(VARIANTS) == {
        "single",
        "specialists",
        "route_all",
        "no-self-correction",
        "use_critic",
        "majority",
        "crewai",
    }
    assert variant_config("single", model="m").mode == "single"
    assert variant_config("route_all", model="m").route_all is True
    assert variant_config("no-self-correction", model="m").self_correct is False
    assert variant_config("use_critic", model="m").use_critic is True
    assert variant_config("majority", model="m").aggregation == "majority"
    spec = variant_config("specialists", model="m")
    assert (spec.mode, spec.triage_model, spec.draft_model) == ("specialists", "m", "m")
    # The crewai variant changes the framework and nothing else.
    crew = variant_config("crewai", model="m")
    assert crew.crew == "crewai"
    assert replace(crew, crew="langgraph", budget=spec.budget) == spec
    assert all(variant_config(v, model="m").crew == "langgraph" for v in VARIANTS if v != "crewai")
    with pytest.raises(KeyError):
        variant_config("nope", model="m")


def test_a_delivered_brief_passes_and_is_traced(corpus):
    llm = ScriptedLLM(
        replies=[
            j(maybe_relevant=True, why="permits"),
            j(relevant=True, why="renewals", confidence="high"),
            j(brief="Renewals are filed online [32026D0001].", citations=["32026D0001"]),
        ]
    )
    agent = GraphAgent(llm=llm, config=variant_config("single", model="mock"), corpus=corpus)
    report = run_suite(agent, [task(True)], variant="single")
    assert report.summary.passed == 1
    steps = [s.name for s in report.runs[0].steps]
    assert steps[0] == "triage" and "draft" in steps and "cite_check" in steps


def test_a_triage_miss_is_its_own_failure_kind(corpus):
    llm = ScriptedLLM(replies=[j(maybe_relevant=False, why="no")])
    agent = GraphAgent(llm=llm, config=variant_config("specialists", model="mock"), corpus=corpus)
    report = run_suite(agent, [task(True)], variant="specialists")
    assert report.failures == {"false_negative:triage": 1}


def test_an_assessor_miss_is_its_own_failure_kind(corpus):
    llm = ScriptedLLM(
        replies=[j(maybe_relevant=True, why="maybe")],
        default=j(relevant=False, why="no", confidence="high"),
    )
    agent = GraphAgent(llm=llm, config=variant_config("single", model="mock"), corpus=corpus)
    report = run_suite(agent, [task(True)], variant="single")
    assert report.failures == {"false_negative:assess": 1}


def test_a_brief_refused_by_the_citation_check_counts_as_not_delivered():
    state = {"relevant": True, "brief": "x", "citations": ["X"], "cite_errors": ["e"]}
    result = to_result(state)
    assert result["relevant"] is False
    assert result["outcome"] == "dropped_ungrounded"
    ok, kind = relevance_decision()({"expected": {"relevant": True}}, result)
    assert (ok, kind) == (False, "dropped_ungrounded")


def test_the_spend_cap_stops_the_suite_rather_than_scoring_it(corpus):
    llm = CappedLLM(ScriptedLLM(default=j(maybe_relevant=False, why="no")), cap_usd=0.0)
    agent = GraphAgent(llm=llm, config=variant_config("single", model="mock"), corpus=corpus)
    with pytest.raises(SpendCapReached):
        run_suite(agent, [task(False)], variant="single", abort_on=(SpendCapReached,))


def test_the_cap_counts_what_was_spent():
    from regwatch.agent.llm import LLMReply

    class Fixed:
        model = "claude-haiku-4-5"

        def complete(self, system, user, *, max_tokens=1024):
            return LLMReply(text="{}", model=self.model, tokens_in=1_000_000, tokens_out=0)

    llm = CappedLLM(Fixed(), cap_usd=1.5)
    llm.complete("s", "u")
    assert llm.calls == 1
    assert llm.spent_usd > 0
    with pytest.raises(SpendCapReached):
        while True:
            llm.complete("s", "u")


def test_the_mock_scores_against_real_labels_when_given_them():
    """With truth, a mock of accuracy 1.0 passes every task whatever the title."""
    tasks = [task(False), task(True)]
    tasks[1].id = "other"
    tasks[1].input = {**tasks[1].input, "document_id": "32026D0002"}
    tasks[1].expected = {"relevant": True, "must_cite": "32026D0002"}
    report = run_suite(make_mock_agent(accuracy=1.0, truth=truth_from(tasks)), tasks)
    assert report.summary.success_rate == 1.0


def test_a_run_of_every_variant_leaves_out_one_whose_extra_is_missing(monkeypatch):
    """Step 3's report must not start needing CrewAI; the skip is named, not silent."""
    monkeypatch.setattr(real_agent, "installed", lambda v: v != "crewai")
    run, skipped = default_variants()
    assert skipped == ["crewai"]
    assert run == [v for v in VARIANTS if v != "crewai"]

    monkeypatch.setattr(real_agent, "installed", lambda v: True)
    assert default_variants() == (list(VARIANTS), [])


def test_a_refused_brief_is_reported_with_the_check_that_refused_it():
    def agent(task_input, rec):
        return {"relevant": False, "outcome": "cite_check_failed", "cite_errors": ["figure:51"]}

    report = run_suite(agent, [task(True)], variant="single").to_dict()

    assert report["outcomes"][0]["detail"] == {
        "outcome": "cite_check_failed",
        "cite_errors": ["figure:51"],
    }


def _run_evals():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_evals.py"
    spec = importlib.util.spec_from_file_location("run_evals", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _factory_args(tmp_path, retrieval: str) -> argparse.Namespace:
    return argparse.Namespace(
        model="claude-haiku-4-5",
        spend_cap=0.01,
        s3=None,
        raw=str(tmp_path),
        retrieval=retrieval,
        index_dir=str(tmp_path / "no-index"),
    )


@pytest.fixture
def _key(monkeypatch, offline):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-" + "0" * 40)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)


def test_the_agent_searches_with_the_method_asked_for(tmp_path, _key):
    _, build, _ = _run_evals().real_agent_factory(_factory_args(tmp_path, "bm25"))

    assert build("single").corpus.describe()["variant"] == "bm25"


def test_a_search_method_that_cannot_run_stops_the_eval_before_any_call(tmp_path, _key):
    """Falling back would report BM25's score under the other method's name."""
    with pytest.raises(SystemExit, match="--retrieval hybrid cannot run"):
        _run_evals().real_agent_factory(_factory_args(tmp_path, "hybrid"))
