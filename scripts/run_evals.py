#!/usr/bin/env python3
"""Run the golden set and print the numbers. This is the command the README quotes.

    python scripts/run_evals.py                      # baseline, mock agent, free
    python scripts/run_evals.py --ablate             # baseline + every mock variant
    python scripts/run_evals.py --gate 0.80          # fail the build below 80%
    python scripts/run_evals.py --out reports/

    python scripts/run_evals.py --agent real --raw raw --out reports
                                                     # every real variant, real cost
    python scripts/run_evals.py --agent real --raw raw --variants specialists,crewai
                                                     # LangGraph's panel against CrewAI's
    python scripts/run_evals.py --agent real --raw raw --variants specialists --retrieval hybrid
                                                     # the agent on another search method

The mock proves the loop and says nothing about quality. `--agent real` runs the
LangGraph agent on a real model, once per variant in `regwatch.evals.real_agent.
VARIANTS`, over documents read from the raw store, and stops at `--spend-cap`.
The `crewai` variant runs the specialist panel as a CrewAI crew inside the same
graph. It needs `make install-crewai`; without it, a run of every variant skips
it and says so.

Unsure labels are not scored: no grader can be fair to them. They are counted
and reported as excluded.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from regwatch.evals.harness import Report, Task, gate, load_tasks, run_suite  # noqa: E402
from regwatch.evals.mock_agent import make_mock_agent, truth_from  # noqa: E402
from regwatch.metrics import compare  # noqa: E402

# Each ablation changes exactly one thing, so each delta has one cause. The
# accuracy figures here are the HYPOTHESIS the mock encodes, not a measurement:
# a cheaper drafting model is assumed to lose accuracy, a larger triage model to
# gain a little. The real agent's variants are in regwatch/evals/real_agent.py.
ABLATIONS = {
    "no-self-correction": dict(self_correct=False),
    "haiku-draft": dict(draft_model="haiku", accuracy=0.65),
    "sonnet-triage": dict(triage_model="sonnet", accuracy=0.85),
}

#: Below this many scored tasks a rate is not worth quoting (docs/EVAL.md).
QUOTABLE_N = 20
MODEL = "claude-haiku-4-5"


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
    print(f"Against {baseline.variant}")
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


def breakdown(report: Report, tasks: list[Task]) -> dict[str, dict[str, dict[str, int]]]:
    """Passed / n per language and per label, so an average cannot hide a weak
    language or a class the agent always gets wrong (docs/EVAL.md)."""
    by_id = {t.id: t for t in tasks}
    cuts: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: {"passed": 0, "n": 0})
    )
    for o in report.outcomes:
        t = by_id[o.task_id]
        keys = {
            "language": t.input.get("language", "?"),
            "label": "relevant" if t.expected.get("relevant") else "not relevant",
            "origin": (t.provenance or {}).get("origin", "?"),
        }
        for cut, value in keys.items():
            cell = cuts[cut][value]
            cell["n"] += 1
            cell["passed"] += int(o.passed)
    return {k: dict(v) for k, v in cuts.items()}


def real_agent_factory(args):
    """Build the real model, corpus and spend cap once; return a per-variant builder."""
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")

    from regwatch.agent.llm import (
        DEFAULT_KEY_PARAMETER,
        AnthropicLLM,
        api_key_from_ssm,
        check_api_key,
    )
    from regwatch.agent.tracing import Tracing, TracingKeyError
    from regwatch.corpus import Corpus
    from regwatch.evals.real_agent import CappedLLM, GraphAgent, variant_config
    from regwatch.retrieval import RetrievalUnavailable, build_retriever
    from regwatch.sources.base import RawStore

    if os.environ.get("ANTHROPIC_API_KEY"):
        key = check_api_key(os.environ["ANTHROPIC_API_KEY"], source="ANTHROPIC_API_KEY")
    else:
        key = api_key_from_ssm(
            os.environ.get("REGWATCH_ANTHROPIC_KEY_PARAM", DEFAULT_KEY_PARAMETER)
        )
    llm = CappedLLM(AnthropicLLM(model=args.model, api_key=key), cap_usd=args.spend_cap)
    try:
        # Each variant's runs are tagged with its name in LangSmith.
        tracing = Tracing.from_env()
    except TracingKeyError as exc:
        raise SystemExit(f"{exc}\nUnset LANGSMITH_TRACING to run without tracing.") from None

    if args.s3:
        from regwatch.sources.s3store import S3RawStore

        store = S3RawStore(bucket=args.s3)
    else:
        store = RawStore(args.raw)
    try:
        # Strict: a method that quietly answered with BM25 would report BM25's
        # score under its own name.
        corpus = build_retriever(
            args.retrieval, Corpus(store=store), index_dir=args.index_dir, strict=True
        )
    except RetrievalUnavailable as exc:
        raise SystemExit(f"--retrieval {args.retrieval} cannot run: {exc}") from None

    def build(variant: str):
        return GraphAgent(
            llm=llm,
            config=variant_config(variant, model=args.model),
            corpus=corpus,
            variant=variant,
            tracing=tracing,
        )

    return llm, build, tracing


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--golden", default="evals/golden/relevance.json")
    ap.add_argument("--agent", default="mock", choices=["mock", "real"])
    ap.add_argument("--ablate", action="store_true", help="also run every mock ablation")
    ap.add_argument(
        "--variants",
        default=None,
        help="real agent: comma-separated variants (default: all of them)",
    )
    ap.add_argument("--repeat", type=int, default=1, help="real agent: runs per variant")
    ap.add_argument("--model", default=MODEL, help="real agent: model for every step")
    ap.add_argument("--raw", default="raw", help="real agent: raw store with the documents")
    ap.add_argument("--s3", default=None, help="real agent: read documents from this bucket")
    ap.add_argument(
        "--retrieval",
        default="bm25",
        help="real agent: bm25, vector, hybrid or hybrid+rerank. Stops if it cannot run as itself",
    )
    ap.add_argument("--index-dir", default=None, help="real agent: the vector index to search")
    ap.add_argument(
        "--spend-cap",
        type=float,
        default=2.0,
        metavar="USD",
        help="real agent: stop before any call once this much has been spent",
    )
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

    all_tasks = load_tasks(args.golden)
    if not all_tasks:
        raise SystemExit(f"No tasks in {args.golden}")
    unsure = [t for t in all_tasks if t.expected.get("relevant") is None]
    tasks = [t for t in all_tasks if t.expected.get("relevant") is not None]

    placeholders = [t for t in tasks if "placeholder" in t.tags]
    warnings = []
    if placeholders:
        warnings.append(
            f"{len(placeholders)} of {len(tasks)} tasks are placeholders. "
            "These numbers mean nothing until the golden set holds real entries."
        )
    if len(tasks) < QUOTABLE_N:
        warnings.append(
            f"only {len(tasks)} scored tasks; below {QUOTABLE_N} a rate is not worth quoting."
        )
    for w in warnings:
        print(f"\n  WARNING: {w}", file=sys.stderr)
    if unsure:
        print(f"\n  {len(unsure)} unsure labels excluded from scoring.", file=sys.stderr)

    reports: list[Report] = []
    spent = None
    if args.agent == "mock":
        truth = truth_from(tasks)
        reports.append(
            run_suite(make_mock_agent(variant="baseline", truth=truth), tasks, variant="baseline")
        )
        if args.ablate:
            for name, overrides in ABLATIONS.items():
                agent = make_mock_agent(variant=name, truth=truth, **overrides)
                reports.append(run_suite(agent, tasks, variant=name))
    else:
        from regwatch.evals.real_agent import (
            NEEDS_EXTRA,
            VARIANTS,
            SpendCapReached,
            default_variants,
            installed,
        )
        from regwatch.retrieval import RetrievalUnavailable

        if args.variants:
            names = args.variants.split(",")
        else:
            names, skipped = default_variants()
            for name in skipped:
                print(
                    f"\n  Skipping variant {name}: the {NEEDS_EXTRA[name]} extra is not "
                    f"installed (make install-{NEEDS_EXTRA[name]}).",
                    file=sys.stderr,
                )
        unknown = [n for n in names if n not in VARIANTS]
        if unknown:
            raise SystemExit(f"Unknown variants {unknown}; known: {', '.join(VARIANTS)}")
        missing = [n for n in names if not installed(n)]
        if missing:
            raise SystemExit(
                f"Variants {missing} need an optional extra that is not installed: "
                + ", ".join(f"make install-{NEEDS_EXTRA[n]}" for n in missing)
            )
        llm, build, tracing = real_agent_factory(args)
        print(f"\nReal agent, {args.model}, {len(tasks)} tasks, variants: {', '.join(names)}")
        print(
            f"Search: {args.retrieval}. Spend cap ${args.spend_cap:.2f}. "
            f"LangSmith tracing: {tracing.describe()}.\n"
        )
        try:
            for r in range(args.repeat):
                for name in names:
                    label = name if args.repeat == 1 else f"{name}#{r + 1}"
                    rep = run_suite(
                        build(name),
                        tasks,
                        variant=label,
                        abort_on=(SpendCapReached, RetrievalUnavailable),
                    )
                    reports.append(rep)
                    s = rep.summary
                    print(
                        f"  {label:<22} {s.passed}/{s.n} passed  "
                        f"${s.cost_total_usd:.4f}  (spent so far ${llm.spent_usd:.4f})"
                    )
        except (SpendCapReached, RetrievalUnavailable) as exc:
            print(f"\nSTOPPED: {exc}. Completed variants are reported below.", file=sys.stderr)
        finally:
            tracing.flush()
        spent = {"usd": round(llm.spent_usd, 6), "calls": llm.calls, "cap_usd": args.spend_cap}

    if not reports:
        raise SystemExit("No variant completed.")

    baseline = next((r for r in reports if r.variant in {"baseline", "single"}), reports[0])
    print_table(reports)
    for rep in reports:
        print_failures(rep)
    print_ablation(baseline, [r for r in reports if r is not baseline])

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        payload = {
            "generated_at": datetime.now(UTC).isoformat(),
            "golden": args.golden,
            "agent": args.agent,
            "model": args.model if args.agent == "real" else "mock",
            "retrieval": args.retrieval if args.agent == "real" else None,
            "tasks": len(tasks),
            "unsure_excluded": len(unsure),
            "placeholders": len(placeholders),
            "warnings": warnings,
            "spent": spent,
            "reports": [{**r.to_dict(), "breakdown": breakdown(r, tasks)} for r in reports],
        }
        path = out / f"eval-{args.agent}-{stamp}.json"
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
