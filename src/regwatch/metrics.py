"""Turning runs into the numbers the project reports.

Three headline numbers, and one comparison:

* task success rate — against a golden set, scored by an explicit grader
* latency — p50 and p95, because the average hides the users having a bad time
* cost per task — mean and p95

and `compare()`, which puts a variant next to the baseline so an ablation can be
read in one table. Stdlib only, so the harness has nothing to install.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from statistics import mean


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile. `p` is 0–100.

    Returns 0.0 for an empty input rather than raising: a summary of nothing is
    reported as nothing, so a missing variant cannot crash a comparison table.
    """
    if not values:
        return 0.0
    if not 0 <= p <= 100:
        raise ValueError(f"percentile p must be 0–100, got {p}")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * (p / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * frac)


@dataclass
class Summary:
    """One variant's results over a golden set."""

    variant: str
    n: int = 0
    passed: int = 0
    failed: int = 0
    errored: int = 0
    success_rate: float = 0.0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    cost_mean_usd: float = 0.0
    cost_p95_usd: float = 0.0
    cost_total_usd: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    steps_mean: float = 0.0
    retries_total: int = 0
    cost_by_step: dict[str, float] = field(default_factory=dict)
    latency_by_step_ms: dict[str, float] = field(default_factory=dict)

    def as_row(self) -> dict[str, object]:
        return {
            "variant": self.variant,
            "n": self.n,
            "success_rate": round(self.success_rate, 4),
            # 2dp so sub-millisecond runs (the mock, and cached paths) do not
            # all display as 0.0 and look broken.
            "latency_p50_ms": round(self.latency_p50_ms, 2),
            "latency_p95_ms": round(self.latency_p95_ms, 2),
            "cost_mean_usd": round(self.cost_mean_usd, 6),
            "cost_total_usd": round(self.cost_total_usd, 4),
            "steps_mean": round(self.steps_mean, 2),
            "retries_total": self.retries_total,
        }


@dataclass
class Outcome:
    """One graded run. `passed` comes from the task's grader, not from the agent."""

    task_id: str
    passed: bool
    latency_ms: float
    cost_usd: float
    steps: int = 0
    retries: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    errored: bool = False
    failure_kind: str | None = None
    cost_by_step: dict[str, float] = field(default_factory=dict)
    latency_by_step_ms: dict[str, float] = field(default_factory=dict)


def summarise(outcomes: Iterable[Outcome], *, variant: str = "baseline") -> Summary:
    items = list(outcomes)
    s = Summary(variant=variant, n=len(items))
    if not items:
        return s

    s.passed = sum(1 for o in items if o.passed)
    s.errored = sum(1 for o in items if o.errored)
    s.failed = s.n - s.passed
    s.success_rate = s.passed / s.n

    latencies = [o.latency_ms for o in items]
    costs = [o.cost_usd for o in items]
    s.latency_p50_ms = percentile(latencies, 50)
    s.latency_p95_ms = percentile(latencies, 95)
    s.cost_mean_usd = mean(costs)
    s.cost_p95_usd = percentile(costs, 95)
    s.cost_total_usd = sum(costs)
    s.tokens_in = sum(o.tokens_in for o in items)
    s.tokens_out = sum(o.tokens_out for o in items)
    s.steps_mean = mean([o.steps for o in items])
    s.retries_total = sum(o.retries for o in items)

    for o in items:
        for name, c in o.cost_by_step.items():
            s.cost_by_step[name] = s.cost_by_step.get(name, 0.0) + c
        for name, ms in o.latency_by_step_ms.items():
            s.latency_by_step_ms[name] = s.latency_by_step_ms.get(name, 0.0) + ms
    return s


@dataclass
class Delta:
    """Variant against baseline. Ratios are variant / baseline."""

    metric: str
    baseline: float
    variant: float

    @property
    def absolute(self) -> float:
        return self.variant - self.baseline

    @property
    def ratio(self) -> float | None:
        if self.baseline == 0:
            return None
        return self.variant / self.baseline

    def describe(self) -> str:
        r = self.ratio
        rel = "n/a" if r is None else f"{r:.2f}x"
        return f"{self.metric}: {self.baseline:.4g} -> {self.variant:.4g} ({rel})"


def compare(baseline: Summary, variant: Summary) -> list[Delta]:
    """The ablation table: what turning this component off actually cost."""
    pairs = [
        ("success_rate", baseline.success_rate, variant.success_rate),
        ("latency_p50_ms", baseline.latency_p50_ms, variant.latency_p50_ms),
        ("latency_p95_ms", baseline.latency_p95_ms, variant.latency_p95_ms),
        ("cost_mean_usd", baseline.cost_mean_usd, variant.cost_mean_usd),
        ("steps_mean", baseline.steps_mean, variant.steps_mean),
    ]
    return [Delta(m, b, v) for m, b, v in pairs]


def failure_breakdown(outcomes: Iterable[Outcome]) -> dict[str, int]:
    """Counts by `failure_kind` — the taxonomy that tells you what to fix next."""
    counts: dict[str, int] = {}
    for o in outcomes:
        if o.passed:
            continue
        key = o.failure_kind or "unclassified"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: kv[1], reverse=True))
