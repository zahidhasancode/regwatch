#!/usr/bin/env python3
"""Check one run's tokens and cost against its LangSmith trace.

    LANGSMITH_TRACING=true python scripts/run_agent.py --limit 2
    python scripts/reconcile_trace.py                    # the last traced run
    python scripts/reconcile_trace.py --run-id 0832b406dc7d4008

The run record (runs/runs.jsonl) is where every cost figure in this project
comes from. A traced run keeps its LangSmith trace id in its metadata; this
reads that trace's LLM runs back from LangSmith and compares them with the
record, step by step: calls, input tokens, output tokens and cost. It compares
what LangSmith reports, not what was sent, so a difference in how LangSmith
counts shows up here.

The key is read the same way as for tracing (LANGSMITH_API_KEY, else SSM), and
LANGSMITH_ENDPOINT and LANGSMITH_PROJECT apply. Reading a trace is free.
Exits 1 if the two disagree.

It reads through `client.runs.query`, the SDK's replacement for `list_runs`
(deprecated, to be removed after 2027-01-31). That API is async, needs the
project's id rather than its name, and gives a root run's totals only with
`include_subtree_usage`; all three found by running it, 2026-12-12.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from regwatch.agent.tracing import SWITCH, Tracing, TracingKeyError, reconcile  # noqa: E402
from regwatch.telemetry import load_runs  # noqa: E402


def pick(runs: list[dict], run_id: str | None) -> dict:
    traced = [r for r in runs if (r.get("meta") or {}).get("trace_id")]
    if run_id:
        traced = [r for r in traced if r.get("run_id") == run_id]
    if not traced:
        raise SystemExit(
            "No traced run found. Run the agent with LANGSMITH_TRACING=true first"
            + (f", or check the run id {run_id}." if run_id else ".")
        )
    return traced[-1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--runs", default="runs/runs.jsonl")
    ap.add_argument("--run-id", help="the run to check (default: the last traced one)")
    ap.add_argument("--wait", type=float, default=60.0, help="seconds to wait for ingestion")
    args = ap.parse_args(argv)

    local = pick(load_runs(args.runs), args.run_id)
    trace_id = local["meta"]["trace_id"]
    try:
        tracing = Tracing.from_env({**os.environ, SWITCH: "true"})
    except TracingKeyError as exc:
        raise SystemExit(str(exc)) from None
    expected = sum(1 for s in local.get("steps", []) if s.get("kind") == "llm")
    llm_runs, root = asyncio.run(
        fetch(tracing.client, tracing.project, trace_id, expected=expected, wait=args.wait)
    )
    traced = [
        {
            "name": r.name,
            "input_tokens": r.prompt_tokens,
            "output_tokens": r.completion_tokens,
            "total_cost": r.total_cost,
        }
        for r in llm_runs
    ]
    result = reconcile(local, traced)

    print(f"run {local['run_id']}  document {local['task_id']}  variant {local['variant']}")
    print(f"trace {trace_id}  project {tracing.project}\n")
    head = f"{'step':<26}{'calls':>12}{'input tokens':>22}{'output tokens':>20}{'cost USD':>26}"
    print(head)
    print(f"{'':<26}{'run / trace':>12}{'run / trace':>22}{'run / trace':>20}{'run / trace':>26}")
    print("-" * len(head))
    for step in result.steps:
        a = result.local.get(step)
        b = result.traced.get(step)
        print(_row(step, a, b))
    print("-" * len(head))
    print(_row("total", result.total("local"), result.total("traced")))
    if root is not None:
        print(
            f"\nLangSmith's own trace total: {root.total_tokens} tokens "
            f"({root.prompt_tokens} in, {root.completion_tokens} out), ${root.total_cost}"
        )
    bad = result.disagreements()
    if bad:
        print(f"\nDISAGREE on: {', '.join(bad)}")
        return 1
    print("\nAgree: every step's calls, tokens and cost match.")
    return 0


USAGE = ["NAME", "PROMPT_TOKENS", "COMPLETION_TOKENS", "TOTAL_TOKENS", "TOTAL_COST"]


async def fetch(
    client: Any, project: str, trace_id: str, *, expected: int, wait: float
) -> tuple[list[Any], Any]:
    """The trace's LLM runs and its root, as LangSmith reports them. Waits up
    to `wait` seconds for ingestion to catch up with the run record."""
    project_ids = [str(client.read_project(project_name=project).id)]
    deadline = time.monotonic() + wait
    while True:
        llm_runs = [
            r
            async for r in client.runs.query(
                project_ids=project_ids, trace_id=trace_id, run_type="llm", selects=USAGE
            )
        ]
        if len(llm_runs) >= expected or time.monotonic() > deadline:
            break
        await asyncio.sleep(5)
    roots = [
        r
        async for r in client.runs.query(
            project_ids=project_ids,
            trace_id=trace_id,
            is_root=True,
            include_subtree_usage=True,
            selects=USAGE,
        )
    ]
    return llm_runs, roots[0] if roots else None


def _row(step, a, b) -> str:
    def pair(x, y, fmt="{}"):
        return (
            f"{fmt.format(x) if x is not None else '-'} / {fmt.format(y) if y is not None else '-'}"
        )

    return (
        f"{step:<26}"
        f"{pair(a and a.calls, b and b.calls):>12}"
        f"{pair(a and a.input_tokens, b and b.input_tokens):>22}"
        f"{pair(a and a.output_tokens, b and b.output_tokens):>20}"
        f"{pair(a and a.cost_usd, b and b.cost_usd, '{:.6f}'):>26}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
