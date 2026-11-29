import json
import math

import pytest

from regwatch.telemetry import (
    JsonlSink,
    MemorySink,
    NoActiveRunError,
    Recorder,
    Status,
    StepKind,
    UnknownModelError,
    cost_usd,
    load_runs,
)


def test_cost_is_derived_from_usage_not_supplied():
    sink = MemorySink()
    rec = Recorder(sink)
    with rec.run("t1"):
        with rec.step("draft", StepKind.LLM, model="haiku") as st:
            st.usage(tokens_in=1_000_000, tokens_out=1_000_000)

    run = sink.runs[0]
    # haiku: 1.00 in + 5.00 out per 1M
    assert run.cost_usd == pytest.approx(6.00)
    assert run.tokens_in == 1_000_000
    assert run.tokens_out == 1_000_000


def test_usage_accumulates_across_calls():
    rec = Recorder(MemorySink())
    with rec.run("t1") as run:
        with rec.step("draft", StepKind.LLM, model="haiku") as st:
            st.usage(tokens_in=500_000)
            st.usage(tokens_in=500_000, tokens_out=1_000_000)
    assert run.cost_usd == pytest.approx(6.00)


def test_cache_reads_are_cheaper_than_input():
    plain = cost_usd("sonnet", tokens_in=1_000_000)
    cached = cost_usd("sonnet", cache_read_tokens=1_000_000)
    assert cached < plain
    assert cached == pytest.approx(0.30)


def test_unknown_model_raises_rather_than_reporting_zero():
    with pytest.raises(UnknownModelError):
        cost_usd("some-model-nobody-priced", tokens_in=100)


def test_failed_step_is_recorded_and_exception_propagates():
    sink = MemorySink()
    rec = Recorder(sink)
    with pytest.raises(ValueError):
        with rec.run("t1"):
            with rec.step("tool", StepKind.TOOL):
                raise ValueError("boom")

    run = sink.runs[0]
    assert run.status is Status.FAILED
    assert "boom" in run.error
    assert run.steps[0].status is Status.FAILED
    # the trace survives the crash
    assert run.steps[0].ended_at is not None


def test_rejected_step_is_not_a_crash():
    sink = MemorySink()
    rec = Recorder(sink)
    with rec.run("t1"):
        with rec.step("send", StepKind.TOOL) as st:
            st.reject("write blocked: needs human approval")

    run = sink.runs[0]
    assert run.status is Status.OK
    assert run.steps[0].status is Status.REJECTED


def test_retries_counted_from_attempt_number():
    sink = MemorySink()
    rec = Recorder(sink)
    with rec.run("t1"):
        with rec.step("query", StepKind.TOOL, attempt=1):
            pass
        with rec.step("query", StepKind.TOOL, attempt=2):
            pass
    assert sink.runs[0].retries == 1


def test_cost_and_latency_break_down_by_step_name():
    sink = MemorySink()
    rec = Recorder(sink)
    with rec.run("t1"):
        with rec.step("triage", StepKind.LLM, model="haiku") as st:
            st.usage(tokens_in=1_000_000)
        with rec.step("draft", StepKind.LLM, model="sonnet") as st:
            st.usage(tokens_in=1_000_000)

    run = sink.runs[0]
    by_step = run.cost_by_step()
    assert by_step["triage"] == pytest.approx(1.00)
    assert by_step["draft"] == pytest.approx(3.00)
    assert set(run.latency_by_step_ms()) == {"triage", "draft"}


def test_step_outside_a_run_is_an_error():
    rec = Recorder(MemorySink())
    with pytest.raises(NoActiveRunError):
        with rec.step("orphan", StepKind.LLM):
            pass


def test_variant_is_recorded_for_ablation():
    sink = MemorySink()
    rec = Recorder(sink)
    with rec.run("t1", variant="no-self-correction"):
        pass
    assert sink.runs[0].variant == "no-self-correction"


def test_jsonl_sink_roundtrips(tmp_path):
    path = tmp_path / "runs" / "runs.jsonl"
    rec = Recorder(JsonlSink(path))
    with rec.run("t1", variant="baseline", source="eurlex"):
        with rec.step("triage", StepKind.LLM, model="haiku") as st:
            st.usage(tokens_in=1000, tokens_out=50)
            st.note(relevant=True)

    rows = load_runs(path)
    assert len(rows) == 1
    row = rows[0]
    assert row["task_id"] == "t1"
    assert row["variant"] == "baseline"
    assert row["meta"]["source"] == "eurlex"
    assert row["steps"][0]["meta"]["relevant"] is True
    assert row["steps"][0]["kind"] == "llm"
    assert row["cost_usd"] > 0
    assert row["latency_ms"] >= 0
    # plain JSON, no Python objects left behind
    json.dumps(row)


def test_load_runs_missing_file_is_empty(tmp_path):
    assert load_runs(tmp_path / "nope.jsonl") == []


def test_load_runs_rejects_corrupt_line(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"ok": 1}\nnot json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line|JSON|bad.jsonl"):
        load_runs(p)


def test_latency_is_positive_and_finite():
    sink = MemorySink()
    rec = Recorder(sink)
    with rec.run("t1"):
        with rec.step("x", StepKind.TOOL):
            pass
    run = sink.runs[0]
    assert math.isfinite(run.latency_ms)
    assert run.latency_ms >= 0
