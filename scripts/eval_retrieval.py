#!/usr/bin/env python3
"""Measure each retrieval variant: recall@k and MRR on labelled tasks, latency
and cost on every query.

    python scripts/eval_retrieval.py                         # golden set, all variants
    python scripts/eval_retrieval.py --variants bm25,hybrid
    python scripts/eval_retrieval.py --agent-queries         # + the agent's own queries
    python scripts/eval_retrieval.py --out reports           # write JSON, merge into latest.json

Recall and MRR need `expected.relevant_citations` in the golden set, which only
the owner writes (see docs/EVAL.md). Until then they are reported as absent,
with n=0, and only latency and cost are real. `--agent-queries` adds the query
the agent makes for each crawled document (its title, scoped to it): no labels,
so latency and cost only.

Variants are built strictly: one that cannot run as itself (no index, no extra,
no credentials) is reported unavailable rather than measured on BM25's results.
The non-BM25 variants make paid Bedrock calls; the worst case is estimated
first, and the run stops if it exceeds --max-cost.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from regwatch.corpus import Corpus  # noqa: E402
from regwatch.evals.retrieval import (  # noqa: E402
    DEFAULT_KS,
    agent_queries,
    format_table,
    load_retrieval_tasks,
    run_variants,
    sample_queries,
)
from regwatch.retrieval import BM25, HYBRID_RERANK, VARIANTS, build_retriever  # noqa: E402
from regwatch.retrieval.settings import (  # noqa: E402
    BedrockSettings,
    index_dir_from_env,
    normalise_variant,
)
from regwatch.sources.base import RawStore  # noqa: E402
from regwatch.telemetry.pricing import cost_usd, rerank_cost_usd  # noqa: E402

# A generous ceiling on tokens per query embedding, for the worst-case estimate.
QUERY_TOKENS_CEILING = 200


def worst_case_usd(n_queries: int, variants: list[str], settings: BedrockSettings) -> float:
    paid = [v for v in variants if v != BM25]
    per_embed = cost_usd(settings.embed_model, tokens_in=QUERY_TOKENS_CEILING)
    total = n_queries * per_embed * len(paid)
    if HYBRID_RERANK in variants:
        total += n_queries * rerank_cost_usd(settings.rerank_model, 1)
    return total


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--golden", default="evals/golden/relevance.json")
    ap.add_argument("--raw", default="raw", help="raw store directory")
    ap.add_argument("--index-dir", default=None)
    ap.add_argument("--variants", default="all", help=f"comma list from {', '.join(VARIANTS)}")
    ap.add_argument("--ks", default=",".join(str(k) for k in DEFAULT_KS))
    ap.add_argument("--agent-queries", action="store_true", help="add the agent's own queries")
    ap.add_argument(
        "--sample",
        type=int,
        metavar="N",
        help="use N of the agent's queries, spread across sources (paid calls scale with N)",
    )
    ap.add_argument("--seed", type=int, default=0, help="seed for --sample")
    ap.add_argument("--max-cost", type=float, default=0.25, metavar="USD")
    ap.add_argument("--out", metavar="DIR", help="write the report JSON here")
    args = ap.parse_args()

    variants = (
        list(VARIANTS)
        if args.variants == "all"
        else [normalise_variant(v) for v in args.variants.split(",") if v.strip()]
    )
    ks = tuple(sorted({int(k) for k in args.ks.split(",")}))
    settings = BedrockSettings.from_env()
    index_dir = args.index_dir or index_dir_from_env()
    corpus = Corpus(store=RawStore(args.raw))

    golden = load_retrieval_tasks(args.golden)
    labelled = [t for t in golden if t.labelled]
    tasks = list(labelled)
    agent_total = 0
    if args.agent_queries:
        queries = agent_queries(corpus)
        agent_total = len(queries)
        if args.sample is not None:
            queries = sample_queries(queries, args.sample, seed=args.seed)
        tasks += queries
    placeholders = sum(1 for t in golden if "placeholder" in t.tags)

    if not labelled:
        print(
            f"\n  No retrieval labels yet: 0 of {len(golden)} golden tasks have "
            f"expected.relevant_citations. Recall and MRR are not reported.\n",
            file=sys.stderr,
        )
    if not tasks:
        print("  Nothing to run. Add --agent-queries to measure latency and cost.\n")

    ceiling = worst_case_usd(len(tasks), variants, settings)
    print(
        f"{len(tasks)} queries x {len(variants)} variants; worst-case Bedrock cost ${ceiling:.4f}"
    )
    if ceiling > args.max_cost:
        raise SystemExit(f"Worst case ${ceiling:.4f} exceeds --max-cost ${args.max_cost:.2f}.")

    make = partial(build_retriever, index_dir=index_dir, settings=settings)
    reports = run_variants(corpus, tasks, variants, make=make, ks=ks)

    print()
    print(format_table(reports, ks))
    for rep in reports:
        if rep.reason:
            print(f"  {rep.variant}: {rep.reason}")
    print()

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        payload = {
            "generated_at": datetime.now(UTC).isoformat(),
            "golden": args.golden,
            "raw": args.raw,
            "index_dir": index_dir,
            "corpus": corpus.stats(),
            "ks": list(ks),
            "golden_tasks": len(golden),
            "labelled_tasks": len(labelled),
            "placeholder_tasks": placeholders,
            "agent_queries": args.agent_queries,
            "agent_queries_available": agent_total,
            "agent_query_sample": args.sample,
            "sample_seed": args.seed if args.sample is not None else None,
            "variants": [r.to_dict() for r in reports],
        }
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        path = out / f"retrieval-{stamp}.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        (out / "retrieval-latest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

        # `make report` runs the agent eval first; this adds the retrieval
        # section to the same latest.json rather than replacing it.
        latest = out / "latest.json"
        merged = json.loads(latest.read_text(encoding="utf-8")) if latest.exists() else {}
        merged["retrieval"] = payload
        latest.write_text(json.dumps(merged, indent=2), encoding="utf-8")
        print(f"Wrote {path} and added it to {latest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
