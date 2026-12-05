#!/usr/bin/env python3
"""Summarise one run over the corpus: cost, latency, where documents went.

    python scripts/run_report.py                       # runs/runs.jsonl + runs/decisions.jsonl
    python scripts/run_report.py --json                # the same, machine-readable

Every figure is derived from the two files the runner writes, so a number in
the README can be traced back to the run that produced it. Exits non-zero if
any step ran on the mock model: a mock run reported as real is the one
mistake this script exists to prevent.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from regwatch.metrics import run_report  # noqa: E402
from regwatch.telemetry.recorder import load_runs  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default="runs/runs.jsonl")
    ap.add_argument("--decisions", default="runs/decisions.jsonl")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    decisions = [json.loads(line) for line in Path(args.decisions).read_text().splitlines() if line]
    r = run_report(load_runs(args.runs), decisions)
    if args.json:
        print(json.dumps(r, indent=2))
    else:
        print(f"documents {r['documents']}  models {', '.join(r['models'])}")
        print("outcomes  " + "  ".join(f"{k} {v}" for k, v in r["outcomes"].items()))
        print(
            f"survived triage {r['survived_triage']}  briefs {r['briefs']}  repairs {r['repairs']}"
        )
        print(f"tokens in {r['tokens_in']:,}  out {r['tokens_out']:,}")
        print(f"\n{'':14}{'n':>5}{'total $':>10}{'mean $':>10}{'p50 s':>8}{'p95 s':>8}")
        for key in ("all", "triaged_out", "past_triage", "briefs_filed"):
            b = r[key]
            print(
                f"{key:14}{b['n']:>5}{b['cost_total_usd']:>10.4f}{b['cost_mean_usd']:>10.5f}"
                f"{b['latency_p50_ms'] / 1000:>8.1f}{b['latency_p95_ms'] / 1000:>8.1f}"
            )
        print("\ncost by step  " + "  ".join(f"{k} ${v:.4f}" for k, v in r["cost_by_step"].items()))
    if r["untraced"]:
        print(f"\n{r['untraced']} decisions have no trace", file=sys.stderr)
    return 1 if "mock" in r["models"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
