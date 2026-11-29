#!/usr/bin/env python3
"""Run the agent over crawled documents and file what it produces for approval.

    python scripts/run_agent.py --limit 5                 # needs ANTHROPIC_API_KEY
    python scripts/run_agent.py --limit 5 --mock          # no key, no cost

Nothing is delivered. The agent stops at the approval node and the brief lands
in the approval queue, where a person decides. That is the whole point of the
design, so this script has no --send flag and no way to add one.

`--mock` exists so the pipeline can be exercised without a key or a bill. Briefs
it produces are tagged `[MOCK]` and are visibly not real assessments — they
prove the plumbing, not the quality.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from regwatch.agent.graph import AgentConfig, build_agent  # noqa: E402
from regwatch.agent.llm import AnthropicLLM, ScriptedLLM  # noqa: E402
from regwatch.approvals import ApprovalStore, PendingBrief  # noqa: E402
from regwatch.corpus import Corpus  # noqa: E402
from regwatch.sources.base import RawStore  # noqa: E402
from regwatch.sources.s3store import S3RawStore  # noqa: E402
from regwatch.telemetry import JsonlSink, Recorder  # noqa: E402

PROFILE = ROOT / "evals" / "profiles" / "spanish-software-sme.json"


def mock_llm() -> ScriptedLLM:
    """Replies shaped like the real thing, obviously not real."""
    j = json.dumps
    return ScriptedLLM(
        replies=[],
        model="mock",
        default=j(
            {
                "maybe_relevant": True,
                "relevant": True,
                "in_scope": True,
                "confidence": "low",
                "why": "[MOCK] no model was called; this is plumbing output.",
                "brief": "[MOCK] This brief was generated without a model.",
                "citations": [],
            }
        ),
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--raw", default="raw")
    ap.add_argument("--approvals", default="approvals")
    ap.add_argument("--s3", default=os.environ.get("REGWATCH_BUCKET"))
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--mock", action="store_true", help="no model call, no cost")
    ap.add_argument("--single", action="store_true", help="one generalist instead of specialists")
    ap.add_argument("--runs", default="runs/runs.jsonl", help="where traces are written")
    args = ap.parse_args()

    if args.s3 and not args.local:
        store = S3RawStore(bucket=args.s3)
    else:
        store = RawStore(args.raw)

    if args.mock:
        llm = mock_llm()
        print("Running with a MOCK model: no key, no cost, no real assessment.\n")
    elif os.environ.get("ANTHROPIC_API_KEY"):
        llm = AnthropicLLM(model="claude-haiku-4-5")
        print("Running with claude-haiku-4-5.\n")
    else:
        raise SystemExit(
            "No ANTHROPIC_API_KEY found. Set one in .env, or pass --mock to "
            "exercise the pipeline without a model.\n"
            "Running silently against nothing would look like it worked."
        )

    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    corpus = Corpus(store=store)
    approvals = ApprovalStore(args.approvals)
    rec = Recorder(JsonlSink(args.runs))

    agent = build_agent(
        llm=llm,
        corpus=corpus,
        recorder=rec,
        config=AgentConfig(mode="single" if args.single else "specialists"),
    )

    documents = corpus.documents(limit=args.limit)
    if not documents:
        raise SystemExit("No documents in the store. Run `make crawl` first.")

    filed = skipped = 0
    for doc in documents:
        state = agent.run(
            {
                "document_id": doc["doc_id"],
                "title": doc.get("title", ""),
                "published": doc.get("published", ""),
            },
            profile["profile"],
            thread_id=f"{doc['doc_id']}-{profile['id']}",
        )

        run = rec.sink.runs[-1] if hasattr(rec.sink, "runs") else None
        relevant = state.get("relevant")
        brief_text = state.get("brief", "")

        if not relevant or not brief_text:
            skipped += 1
            print(f"  skip  {doc['doc_id']:<14} not relevant")
            continue

        pending = approvals.put(
            PendingBrief(
                document_id=doc["doc_id"],
                title=doc.get("title", ""),
                published=doc.get("published", ""),
                brief=brief_text,
                citations=state.get("citations", []),
                why=state.get("assessment", {}).get("why", ""),
                company=profile["id"],
                verdict=state.get("verdict", {}),
                critique=state.get("critique", {}),
                cost_usd=getattr(run, "cost_usd", 0.0) if run else 0.0,
                latency_ms=getattr(run, "latency_ms", 0.0) if run else 0.0,
                thread_id=f"{doc['doc_id']}-{profile['id']}",
            )
        )
        filed += 1
        print(f"  filed {doc['doc_id']:<14} {pending.id}  {brief_text[:48]}")

    counts = approvals.counts()
    print(f"\nfiled {filed}  skipped {skipped}")
    print(f"queue: {counts['pending']} pending, {counts['total']} total")
    print(f"traces: {args.runs}")
    print("\nReview them:  make approvals   then open http://127.0.0.1:8000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
