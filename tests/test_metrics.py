import pytest

from regwatch.metrics import (
    Outcome,
    compare,
    failure_breakdown,
    percentile,
    summarise,
)


def mk(task_id, passed, latency, cost, **kw):
    return Outcome(
        task_id=task_id, passed=passed, latency_ms=latency, cost_usd=cost, **kw
    )


def test_percentile_interpolates():
    vals = [1, 2, 3, 4]
    assert percentile(vals, 0) == 1
    assert percentile(vals, 100) == 4
    assert percentile(vals, 50) == pytest.approx(2.5)


def test_percentile_edge_cases():
    assert percentile([], 95) == 0.0
    assert percentile([7], 95) == 7.0
    with pytest.raises(ValueError):
        percentile([1, 2], 101)


def test_summary_headline_numbers():
    outcomes = [
        mk("a", True, 100, 0.01, steps=3),
        mk("b", True, 200, 0.02, steps=5),
        mk("c", False, 900, 0.03, steps=9, failure_kind="wrong_citation"),
    ]
    s = summarise(outcomes, variant="baseline")

    assert s.n == 3
    assert s.passed == 2
    assert s.failed == 1
    assert s.success_rate == pytest.approx(2 / 3)
    assert s.latency_p50_ms == pytest.approx(200)
    assert s.cost_total_usd == pytest.approx(0.06)
    assert s.steps_mean == pytest.approx(17 / 3)


def test_summary_of_nothing_does_not_crash():
    s = summarise([], variant="empty")
    assert s.n == 0
    assert s.success_rate == 0.0
    assert s.latency_p95_ms == 0.0


def test_step_breakdowns_are_summed_across_runs():
    outcomes = [
        mk("a", True, 10, 0.01, cost_by_step={"triage": 0.004, "draft": 0.006}),
        mk("b", True, 10, 0.01, cost_by_step={"triage": 0.002, "draft": 0.008}),
    ]
    s = summarise(outcomes)
    assert s.cost_by_step["triage"] == pytest.approx(0.006)
    assert s.cost_by_step["draft"] == pytest.approx(0.014)


def test_compare_reads_as_an_ablation():
    base = summarise([mk("a", True, 100, 0.10), mk("b", True, 100, 0.10)], variant="baseline")
    variant = summarise(
        [mk("a", True, 50, 0.01), mk("b", False, 50, 0.01)], variant="haiku-triage"
    )

    deltas = {d.metric: d for d in compare(base, variant)}

    # ten times cheaper, twice as fast, but accuracy halved — the real trade-off
    assert deltas["cost_mean_usd"].ratio == pytest.approx(0.1)
    assert deltas["latency_p50_ms"].ratio == pytest.approx(0.5)
    assert deltas["success_rate"].absolute == pytest.approx(-0.5)
    assert "success_rate" in deltas["success_rate"].describe()


def test_compare_handles_zero_baseline():
    base = summarise([mk("a", False, 0, 0.0)], variant="baseline")
    variant = summarise([mk("a", True, 10, 0.01)], variant="v")
    d = {x.metric: x for x in compare(base, variant)}["success_rate"]
    assert d.ratio is None
    assert "n/a" in d.describe()


def test_failure_breakdown_ranks_biggest_bucket_first():
    outcomes = [
        mk("a", False, 1, 0, failure_kind="wrong_citation"),
        mk("b", False, 1, 0, failure_kind="wrong_citation"),
        mk("c", False, 1, 0, failure_kind="gave_up"),
        mk("d", True, 1, 0),
        mk("e", False, 1, 0),  # unclassified
    ]
    counts = failure_breakdown(outcomes)
    assert list(counts) == ["wrong_citation", "gave_up", "unclassified"]
    assert counts["wrong_citation"] == 2
    assert "d" not in counts
