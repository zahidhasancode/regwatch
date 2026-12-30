"""Run a golden set against an agent and produce the headline numbers.

The agent is injected, so the harness works before the agent exists — run it
against a mock today and the measurement loop is already proven. That ordering
matters: an eval harness added after the agent tends to be shaped to flatter it.

    from regwatch.evals.harness import run_suite, load_tasks

    tasks = load_tasks("evals/golden/relevance.json")
    report = run_suite(my_agent, tasks, variant="baseline")
    print(report.summary.as_row())
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..metrics import Outcome, Summary, failure_breakdown, summarise, wilson_interval
from ..telemetry import MemorySink, Recorder, RunRecord, Status

# An agent takes a task's `input` and a Recorder, and returns a result dict.
# It is responsible for opening its own steps; the harness owns the run.
AgentFn = Callable[[dict[str, Any], Recorder], dict[str, Any]]

#: What the report keeps of an agent's result, beside pass or fail. A refused
#: brief is worth nothing to a diagnosis without the check that refused it, and
#: finding out afterwards means paying for the run again.
DETAIL_KEYS = ("outcome", "cite_errors", "error")


@dataclass
class Task:
    id: str
    input: dict[str, Any]
    expected: dict[str, Any] = field(default_factory=dict)
    grader: Any = "relevance_decision"
    tags: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "input": self.input, "expected": self.expected}


@dataclass
class Report:
    variant: str
    outcomes: list[Outcome]
    runs: list[RunRecord]
    summary: Summary
    failures: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        lo, hi = wilson_interval(self.summary.passed, self.summary.n)
        return {
            "variant": self.variant,
            "summary": self.summary.as_row(),
            # The noise in the rate at this n: quote it beside the rate.
            "success_rate_ci95": [round(lo, 4), round(hi, 4)],
            # The ids the provider reported, not the alias asked for.
            "model_ids": sorted({s.model for r in self.runs for s in r.steps if s.model}),
            "failures": self.failures,
            "cost_by_step": {k: round(v, 6) for k, v in self.summary.cost_by_step.items()},
            "latency_by_step_ms": {
                k: round(v, 1) for k, v in self.summary.latency_by_step_ms.items()
            },
            # Per task, so a rate can be re-cut (by language, by how the task
            # was sampled) without running the suite again.
            "outcomes": [
                {
                    "task_id": o.task_id,
                    "passed": o.passed,
                    "failure_kind": o.failure_kind,
                    "latency_ms": round(o.latency_ms, 1),
                    "cost_usd": round(o.cost_usd, 6),
                    "detail": o.detail,
                }
                for o in self.outcomes
            ],
        }


def load_tasks(path: str | Path) -> list[Task]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw["tasks"] if isinstance(raw, dict) else raw
    return [
        Task(
            id=t["id"],
            input=t.get("input", {}),
            expected=t.get("expected", {}),
            grader=t.get("grader", "relevance_decision"),
            tags=t.get("tags", []),
            provenance=t.get("provenance", {}),
        )
        for t in items
    ]


def run_suite(
    agent: AgentFn,
    tasks: Sequence[Task] | Iterable[Task],
    *,
    variant: str = "baseline",
    on_error: str = "record",
    abort_on: tuple[type[BaseException], ...] = (),
) -> Report:
    """Run every task once and grade it.

    `on_error="record"` treats an agent crash as a failed task and keeps going,
    which is what you want for a suite. `on_error="raise"` is for debugging one task.
    `abort_on` names errors that stop the suite instead, such as a spend cap:
    recording every later task as a crash would turn a stop into a score.
    """
    from . import graders as graders_mod  # local import keeps the module import-light

    sink = MemorySink()
    rec = Recorder(sink)
    outcomes: list[Outcome] = []
    tasks = list(tasks)

    for task in tasks:
        grader = graders_mod.build(task.grader)
        result: dict[str, Any] = {}
        errored = False

        try:
            with rec.run(task.id, variant=variant):
                result = agent(task.input, rec) or {}
        except Exception as exc:  # noqa: BLE001 — a crash is a data point, not a stop
            if on_error == "raise" or isinstance(exc, abort_on):
                raise
            errored = True
            result = {"error": f"{type(exc).__name__}: {exc}"}

        run = sink.runs[-1]

        if errored:
            passed, kind = False, "agent_error"
        else:
            passed, kind = grader(task.as_dict(), result)
            if run.status is Status.FAILED:
                passed, kind = False, kind or "run_failed"

        outcomes.append(
            Outcome(
                task_id=task.id,
                passed=passed,
                latency_ms=run.latency_ms,
                cost_usd=run.cost_usd,
                steps=len(run.steps),
                retries=run.retries,
                tokens_in=run.tokens_in,
                tokens_out=run.tokens_out,
                errored=errored,
                failure_kind=None if passed else kind,
                cost_by_step=run.cost_by_step(),
                latency_by_step_ms=run.latency_by_step_ms(),
                detail={k: result[k] for k in DETAIL_KEYS if result.get(k)},
            )
        )

    return Report(
        variant=variant,
        outcomes=outcomes,
        runs=list(sink.runs),
        summary=summarise(outcomes, variant=variant),
        failures=failure_breakdown(outcomes),
    )


def gate(report: Report, *, min_success_rate: float, max_cost_usd: float | None = None) -> None:
    """Fail the build if quality regressed. Called from CI.

    Raises SystemExit with a message naming what broke, so the CI log says why
    without anyone opening the artefacts.
    """
    problems = []
    if report.summary.success_rate < min_success_rate:
        problems.append(
            f"success rate {report.summary.success_rate:.1%} below gate {min_success_rate:.1%}"
        )
    if max_cost_usd is not None and report.summary.cost_mean_usd > max_cost_usd:
        problems.append(
            f"mean cost ${report.summary.cost_mean_usd:.4f} above gate ${max_cost_usd:.4f}"
        )
    if problems:
        top = ", ".join(f"{k}={v}" for k, v in list(report.failures.items())[:3])
        raise SystemExit(
            "EVAL GATE FAILED: " + "; ".join(problems) + (f" | top failures: {top}" if top else "")
        )
