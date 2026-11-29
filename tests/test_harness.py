import json

import pytest

from regwatch.evals.graders import build, cites_sources, no_ungrounded_claims
from regwatch.evals.harness import Task, gate, load_tasks, run_suite
from regwatch.evals.mock_agent import make_mock_agent
from regwatch.metrics import compare

GOLDEN = "evals/golden/relevance.json"


def test_golden_set_loads_and_is_well_formed():
    tasks = load_tasks(GOLDEN)
    assert tasks, "golden set is empty"
    for t in tasks:
        assert t.id
        assert "document_id" in t.input
        assert t.expected != {}, f"{t.id} has no expected value to grade against"
        build(t.grader)  # every grader spec must be constructible


def test_suite_runs_end_to_end_without_network_or_keys():
    tasks = load_tasks(GOLDEN)
    report = run_suite(make_mock_agent(), tasks, variant="baseline")

    assert report.summary.n == len(tasks)
    assert 0.0 <= report.summary.success_rate <= 1.0
    assert report.summary.cost_total_usd > 0
    assert report.summary.latency_p95_ms >= report.summary.latency_p50_ms
    # every task produced a trace
    assert len(report.runs) == len(tasks)
    assert all(r.steps for r in report.runs)


def test_report_is_json_serialisable():
    report = run_suite(make_mock_agent(), load_tasks(GOLDEN))
    json.dumps(report.to_dict())
    assert "cost_by_step" in report.to_dict()


def test_variants_are_comparable():
    tasks = load_tasks(GOLDEN)
    base = run_suite(make_mock_agent(accuracy=1.0), tasks, variant="baseline")
    worse = run_suite(
        make_mock_agent(variant="cheap", accuracy=0.0, self_correct=False, draft_model="haiku"),
        tasks,
        variant="cheap",
    )

    deltas = {d.metric: d for d in compare(base.summary, worse.summary)}
    assert deltas["success_rate"].absolute < 0          # cheaper variant is worse
    assert deltas["cost_mean_usd"].variant < deltas["cost_mean_usd"].baseline


def test_agent_crash_is_recorded_not_raised():
    def broken(_input, _rec):
        raise RuntimeError("provider timeout")

    tasks = load_tasks(GOLDEN)
    report = run_suite(broken, tasks, variant="broken")

    assert report.summary.success_rate == 0.0
    assert report.failures["agent_error"] == len(tasks)
    assert all(o.errored for o in report.outcomes)


def test_agent_crash_can_be_raised_for_debugging():
    def broken(_input, _rec):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        run_suite(broken, load_tasks(GOLDEN)[:1], on_error="raise")


def test_gate_passes_and_fails_on_the_right_side():
    report = run_suite(make_mock_agent(accuracy=1.0), load_tasks(GOLDEN))
    gate(report, min_success_rate=0.5)  # does not raise

    with pytest.raises(SystemExit, match="success rate"):
        gate(report, min_success_rate=1.01)

    with pytest.raises(SystemExit, match="cost"):
        gate(report, min_success_rate=0.0, max_cost_usd=0.0)


def test_citation_grader_catches_missing_and_wrong():
    g = cites_sources(min_citations=1)
    task = {"expected": {"must_cite": "DOC-1"}}
    assert g(task, {"citations": ["DOC-1"]}) == (True, None)
    assert g(task, {"citations": []}) == (False, "missing_citation")
    assert g(task, {"citations": ["DOC-9"]}) == (False, "wrong_citation")


def test_ungrounded_article_reference_is_caught():
    g = no_ungrounded_claims()
    grounded = {
        "brief": "Article 5 applies.",
        "citations": ["DOC-1"],
        "source_text": ["... Article 5 of the Regulation ..."],
    }
    invented = {
        "brief": "Article 99 applies.",
        "citations": ["DOC-1"],
        "source_text": ["... Article 5 of the Regulation ..."],
    }
    assert g({}, grounded) == (True, None)
    assert g({}, invented) == (False, "ungrounded_article_reference")


def test_unknown_grader_name_is_rejected():
    with pytest.raises(KeyError):
        build({"name": "does_not_exist"})


def test_task_ids_are_unique():
    ids = [t.id for t in load_tasks(GOLDEN)]
    assert len(ids) == len(set(ids))


def test_mock_agent_is_deterministic():
    tasks = load_tasks(GOLDEN)
    a = run_suite(make_mock_agent(), tasks, variant="baseline")
    b = run_suite(make_mock_agent(), tasks, variant="baseline")
    assert [o.passed for o in a.outcomes] == [o.passed for o in b.outcomes]


def test_task_round_trip():
    t = Task(id="x", input={"document_id": "D"}, expected={"relevant": True})
    assert t.as_dict()["expected"]["relevant"] is True
