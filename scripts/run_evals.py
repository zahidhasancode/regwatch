#!/usr/bin/env python3
"""Run the golden set and print the numbers. This is the command the README quotes.

    python scripts/run_evals.py                      # baseline, mock agent
    python scripts/run_evals.py --ablate             # baseline + every variant
    python scripts/run_evals.py --gate 0.80          # fail the build below 80%
    python scripts/run_evals.py --out reports/

Until the real agent exists this runs the mock, which proves the loop but says
nothing about quality. `--agent real` switches over once `regwatch.agent` lands.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from regwatch.evals.harness import Report, gate, load_tasks, run_suite  # noqa: E402
from regwatch.evals.mock_agent import make_mock_agent  # noqa: E402
from regwatch.metrics import compare  # noqa: E402

# Each ablation changes exactly one thing, so each delta has one cause. The
# accuracy figures here are the HYPOTHESIS the mock encodes, not a measurement:
# a cheaper drafting model is assumed to lose accuracy, a larger triage model to
# gain a little. Replace these with the real agent and the numbers become real.
ABLATIONS = {
    "no-self-correction": dict(self_correct=False),
    "haiku-draft": dict(draft_model="haiku", accuracy=0.65),
    "sonnet-triage": dict(triage_model="sonnet", accuracy=0.85),
}


def build_agent(kind: str, variant: str, **overrides):
    if kind == "mock":
        return make_mock_agent(variant=variant, **overrides)
    raise SystemExit(
        f"Unknown agent {kind!r}. Only 'mock' exists so far — wire the real one "
        f"in build_agent() when regwatch.agent is ready."
    )


def print_table(reports: list[Report]) -> None:
    cols = [
        "variant",
        "n",
        "success_rate",
        "latency_p50_ms",
        "latency_p95_ms",
        "cost_mean_usd",
        "steps_mean",
        "retries_total",
    ]
    rows = [r.summary.as_row() for r in reports]
    widths = {c: max(len(c), *(len(f"{row[c]}") for row in rows)) for c in cols}

    print()
    print("  ".join(c.ljust(widths[c]) for c in cols))
    print("  ".join("-" * widths[c] for c in cols))
    for row in rows:
        print("  ".join(f"{row[c]}".ljust(widths[c]) for c in cols))
    print()


def print_ablation(baseline: Report, others: list[Report]) -> None:
    if not others:
        return
    print("Ablation against baseline")
    print("-" * 60)
    for rep in others:
        print(f"\n  {rep.variant}")
        for d in compare(baseline.summary, rep.summary):
            print(f"    {d.describe()}")
    print()


def print_failures(report: Report) -> None:
    if not report.failures:
        print(f"No failures in {report.variant}.\n")
        return
    print(f"Failure taxonomy ({report.variant}) — fix the top bucket first")
    print("-" * 60)
    total = sum(report.failures.values())
    for kind, n in report.failures.items():
        print(f"  {kind:<34} {n:>4}  ({n / total:.0%} of failures)")
    print()


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--golden", default="evals/golden/relevance.json")
    ap.add_argument("--agent", default="mock", choices=["mock", "real"])
    ap.add_argument("--ablate", action="store_true", help="also run every ablation variant")
    ap.add_argument(
        "--gate",
        type=float,
        metavar="RATE",
        help="exit non-zero if baseline success rate is below RATE",
    )
    ap.add_argument(
        "--max-cost",
        type=float,
        metavar="USD",
        help="exit non-zero if mean cost per task exceeds USD",
    )
    ap.add_argument("--out", metavar="DIR", help="write the report JSON here")
    args = ap.parse_args()

    tasks = load_tasks(args.golden)
    if not tasks:
        raise SystemExit(f"No tasks in {args.golden}")

    placeholders = [t for t in tasks if "placeholder" in t.tags]
    if placeholders:
        print(
            f"\n  WARNING: {len(placeholders)} of {len(tasks)} tasks are placeholders.\n"
            f"  These numbers mean nothing until the golden set holds real entries.\n",
            file=sys.stderr,
        )

    baseline = run_suite(build_agent(args.agent, "baseline"), tasks, variant="baseline")
    reports = [baseline]

    if args.ablate:
        for name, overrides in ABLATIONS.items():
            reports.append(
                run_suite(build_agent(args.agent, name, **overrides), tasks, variant=name)
            )

    print_table(reports)
    print_failures(baseline)
    print_ablation(baseline, reports[1:])

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        payload = {
            "generated_at": datetime.now(UTC).isoformat(),
            "golden": args.golden,
            "agent": args.agent,
            "tasks": len(tasks),
            "placeholders": len(placeholders),
            "reports": [r.to_dict() for r in reports],
        }
        path = out / f"eval-{stamp}.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        (out / "latest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote {path}")

    if args.gate is not None or args.max_cost is not None:
        gate(
            baseline,
            min_success_rate=args.gate if args.gate is not None else 0.0,
            max_cost_usd=args.max_cost,
        )
        print("Eval gate passed.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
