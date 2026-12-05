#!/usr/bin/env python3
"""Build the LlamaIndex vector index over the raw store, on Bedrock.

    python scripts/build_index.py --dry-run          # chunks and estimated cost, no call
    python scripts/build_index.py                    # asks before embedding
    python scripts/build_index.py --yes              # embeds without asking

Raw store -> LangChain loader and article splitter -> LlamaIndex nodes ->
Titan embeddings on Bedrock -> files in index/. Every embedding call is a paid
call, so the estimate is printed first and nothing is sent without a yes. The
real token count and cost, as Titan reported them, go into index/manifest.json.

Needs the retrieval extra (`make install-retrieval`) and AWS credentials from
the usual chain, or a named profile in REGWATCH_AWS_PROFILE.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from regwatch.retrieval.settings import BedrockSettings, index_dir_from_env  # noqa: E402
from regwatch.sources.base import RawStore  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--raw", default="raw", help="raw store directory")
    ap.add_argument("--source", default=None, help="limit to one source, e.g. eur-lex")
    ap.add_argument("--index-dir", default=None, help="where to write the index (default: index)")
    ap.add_argument("--dry-run", action="store_true", help="estimate only; make no paid call")
    ap.add_argument("--yes", action="store_true", help="embed without asking")
    ap.add_argument(
        "--max-cost",
        type=float,
        default=0.10,
        metavar="USD",
        help="stop embedding once this much has been spent (default 0.10)",
    )
    args = ap.parse_args()

    try:
        from regwatch.retrieval.bedrock import make_embed_model
        from regwatch.retrieval.index import build_index, estimate, nodes_from_store
        from regwatch.retrieval.metering import BudgetExceeded
    except ImportError as exc:
        raise SystemExit(f"{exc}. Install the extra first: make install-retrieval") from exc

    settings = BedrockSettings.from_env()
    index_dir = args.index_dir or index_dir_from_env()
    store = RawStore(args.raw)

    nodes = nodes_from_store(store, source=args.source)
    if not nodes:
        raise SystemExit(f"No documents with text in {args.raw}/ — crawl first.")
    est = estimate(nodes, model=settings.embed_model)
    print(json.dumps({"estimate": est, "region": settings.embed_region}, indent=2))

    if args.dry_run:
        return 0
    if est["cost_estimate_usd"] > args.max_cost:
        raise SystemExit(
            f"Estimate ${est['cost_estimate_usd']:.4f} exceeds --max-cost ${args.max_cost:.2f}."
        )
    if not args.yes:
        answer = input(
            f"Embed {est['chunks']} chunks with {est['model']} for about "
            f"${est['cost_estimate_usd']:.4f}? [y/N] "
        )
        if answer.strip().lower() not in {"y", "yes"}:
            print("Nothing sent.")
            return 1

    embed_model, meter = make_embed_model(settings, budget_usd=args.max_cost)
    documents = list(store.iter_documents(args.source))
    try:
        manifest = build_index(
            nodes,
            embed_model=embed_model,
            meter=meter,
            persist_dir=index_dir,
            settings=settings,
            documents=documents,
        )
    except BudgetExceeded as exc:
        print(json.dumps({"stopped": str(exc), "usage": meter.meter.as_dict()}, indent=2))
        print(f"No index written; {index_dir}/ is unchanged.", file=sys.stderr)
        return 2
    usage = manifest["usage"]
    print(
        f"Wrote {index_dir}/: {manifest['chunks']} chunks, {usage['calls']} calls, "
        f"{usage['tokens']} tokens, ${usage['cost_usd']:.6f} (as Titan reported them)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
