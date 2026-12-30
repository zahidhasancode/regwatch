#!/usr/bin/env python3
"""Run the agent over crawled documents and file what it produces for approval.

    python scripts/run_agent.py --limit 5                 # real model, real cost
    python scripts/run_agent.py --limit 5 --mock          # no key, no cost
    python scripts/run_agent.py --limit 5 --mock --crew crewai
    python scripts/run_agent.py --limit 5 --route-all     # every specialist, no routing
    python scripts/run_agent.py --profile evals/profiles/spanish-software-sme.json
    LANGSMITH_TRACING=true python scripts/run_agent.py --limit 2   # traced to LangSmith

`--crew` picks the framework that runs the specialist panel: LangGraph's
fan-out (the default) or a CrewAI crew (needs `make install-crewai`). Nothing
else changes between the two, so their traces can be compared.

The key comes from ANTHROPIC_API_KEY if set, otherwise from the SSM parameter
Terraform created (REGWATCH_ANTHROPIC_KEY_PARAM, default
/regwatch-dev/anthropic_api_key). Either way it is checked before the first
call, and a placeholder stops the run instead of failing on a 401 later.

The company is LexFlow AI by default: the project's first real user.

`LANGSMITH_TRACING=true` sends each document's run to LangSmith as one trace,
tagged with its variant and panel, with the content redacted (see the README).
Its key comes from LANGSMITH_API_KEY if set, otherwise from SSM
(REGWATCH_LANGSMITH_KEY_PARAM, default /regwatch-dev/langsmith_api_key). Without
the switch nothing is sent and no key is read.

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
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from regwatch.agent.graph import (  # noqa: E402
    AgentConfig,
    CrewUnavailable,
    build_agent,
    crew_panel,
    outcome,
    variant_name,
)
from regwatch.agent.llm import (  # noqa: E402
    DEFAULT_KEY_PARAMETER,
    AnthropicLLM,
    ApiKeyError,
    ScriptedLLM,
    api_key_from_ssm,
    check_api_key,
)
from regwatch.agent.tracing import Tracing, TracingKeyError  # noqa: E402
from regwatch.approvals import ApprovalStore, PendingBrief  # noqa: E402
from regwatch.corpus import Corpus  # noqa: E402
from regwatch.profiles import company_view, load_profile  # noqa: E402
from regwatch.retrieval import build_retriever  # noqa: E402
from regwatch.sources.base import RawStore  # noqa: E402
from regwatch.sources.s3store import S3RawStore  # noqa: E402
from regwatch.telemetry import JsonlSink, Recorder  # noqa: E402

PROFILE = ROOT / "evals" / "profiles" / "lexflow-ai.json"
MODEL = "claude-haiku-4-5"


def api_key() -> str:
    """The environment wins, so a developer can override; SSM is the default,
    because that is where the deployed system reads it from."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return check_api_key(os.environ["ANTHROPIC_API_KEY"], source="ANTHROPIC_API_KEY")
    return api_key_from_ssm(os.environ.get("REGWATCH_ANTHROPIC_KEY_PARAM", DEFAULT_KEY_PARAMETER))


def agent_config(args: argparse.Namespace, model: str) -> AgentConfig:
    """The agent's configuration from the command line.

    Every step runs on the one model, so say so: the config's defaults
    ("haiku" for triage, "sonnet" for the rest) would otherwise label a step
    that failed before reporting usage as a model that never ran.
    """
    return AgentConfig(
        mode="single" if args.single else "specialists",
        route_all=args.route_all,
        crew=args.crew,
        triage_model=model,
        draft_model=model,
    )


def decision_record(
    doc: dict[str, Any],
    state: dict[str, Any],
    ended: str,
    run: Any,
    profile: dict[str, Any],
    crew: str = "langgraph",
) -> dict[str, Any]:
    """What the agent decided about one document, and on what evidence.

    The trace says what each step cost; this says what it concluded, so a
    skipped document can be checked as well as a filed one. It joins to the
    trace on `run_id`.
    """
    return {
        "run_id": getattr(run, "run_id", None),
        "company": profile["id"],
        "profile_version": profile.get("version"),
        "document_id": doc["doc_id"],
        "source": doc.get("source"),
        # The bytes the agent read, so a label can be checked against the
        # same version. Runs before 2026-12-06 did not record it.
        "sha256": doc.get("sha256"),
        "title": doc.get("title", ""),
        "published": doc.get("published", ""),
        # Which framework ran the panel, so a comparison can split by it.
        "crew": crew,
        "outcome": ended,
        "triage": state.get("triage", {}),
        "retrieved": [
            {
                "citation": c.get("citation"),
                "score": c.get("score"),
                "chars": len(c.get("text", "")),
            }
            for c in state.get("context", [])
        ],
        "findings": state.get("findings", []),
        "verdict": state.get("verdict", {}),
        "brief": state.get("brief", ""),
        "citations": state.get("citations", []),
        "cite_errors": state.get("cite_errors", []),
        "repairs": state.get("repairs", 0),
        "error": state.get("error"),
        "cost_usd": getattr(run, "cost_usd", None),
        "latency_ms": getattr(run, "latency_ms", None),
    }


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


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument(
        "--doc", action="append", default=[], help="run only this document id (repeatable)"
    )
    ap.add_argument("--raw", default="raw")
    ap.add_argument("--approvals", default="approvals")
    ap.add_argument("--s3", default=os.environ.get("REGWATCH_BUCKET"))
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--mock", action="store_true", help="no model call, no cost")
    variant = ap.add_mutually_exclusive_group()
    variant.add_argument(
        "--single", action="store_true", help="one generalist instead of specialists"
    )
    variant.add_argument(
        "--route-all", action="store_true", help="consult every specialist instead of routing"
    )
    ap.add_argument(
        "--crew",
        choices=["langgraph", "crewai"],
        default="langgraph",
        help="framework that runs the specialist panel (crewai needs: make install-crewai)",
    )
    ap.add_argument("--runs", default="runs/runs.jsonl", help="where traces are written")
    ap.add_argument("--profile", default=str(PROFILE), help="company profile JSON")
    ap.add_argument("--model", default=MODEL, help="model for every step")
    ap.add_argument(
        "--retrieval",
        default=None,
        help="bm25 (default), vector, hybrid or hybrid+rerank; also REGWATCH_RETRIEVAL. "
        "Without an index or Bedrock the agent searches with BM25 and says so.",
    )
    ap.add_argument(
        "--decisions",
        default="runs/decisions.jsonl",
        help="what the agent decided per document, and on what evidence",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        # Before the key is read or a document loaded: a missing extra
        # should cost nothing to find out about.
        crew_panel(args.crew)
    except CrewUnavailable as exc:
        raise SystemExit(str(exc)) from None
    try:
        tracing = Tracing.from_env()
    except TracingKeyError as exc:
        raise SystemExit(
            f"{exc}\nWrite the real key to SSM, or unset LANGSMITH_TRACING to run untraced."
        ) from None

    if args.s3 and not args.local:
        store = S3RawStore(bucket=args.s3)
    else:
        store = RawStore(args.raw)

    if args.mock:
        llm = mock_llm()
        print("Running with a MOCK model: no key, no cost, no real assessment.\n")
    else:
        try:
            llm = AnthropicLLM(model=args.model, api_key=api_key())
        except ApiKeyError as exc:
            raise SystemExit(
                f"{exc}\nWrite the real key to SSM (see infra/README.md), or pass --mock "
                "to exercise the pipeline without a model.\n"
                "Running silently against nothing would look like it worked."
            ) from None
        print(f"Running with {args.model}.\n")

    profile = load_profile(args.profile)
    print(f"Company: {profile['id']} (profile v{profile.get('version', '?')})")
    corpus = build_retriever(args.retrieval, Corpus(store=store))
    retrieval = corpus.describe()
    print(f"Retrieval: {retrieval['variant']}", end="")
    print(
        f" (answering with BM25: {retrieval['unavailable']})" if "unavailable" in retrieval else ""
    )
    approvals = ApprovalStore(args.approvals)
    rec = Recorder(JsonlSink(args.runs))

    config = agent_config(args, llm.model)
    variant = variant_name(config)
    agent = build_agent(llm=llm, corpus=corpus, recorder=rec, config=config, tracing=tracing)
    print(f"Specialist panel: {args.crew}")
    print(f"Variant: {variant}")
    print(f"LangSmith tracing: {tracing.describe()}")

    if args.doc:
        wanted = set(args.doc)
        documents = [d for d in corpus.documents(limit=10**6) if d["doc_id"] in wanted]
        missing = wanted - {d["doc_id"] for d in documents}
        if missing:
            raise SystemExit(f"Not in the store: {', '.join(sorted(missing))}")
    else:
        documents = corpus.documents(limit=args.limit)
    if not documents:
        raise SystemExit("No documents in the store. Run `make crawl` first.")

    decisions = Path(args.decisions)
    decisions.parent.mkdir(parents=True, exist_ok=True)
    tally: Counter[str] = Counter()
    for doc in documents:
        state = agent.run(
            {
                "document_id": doc["doc_id"],
                "title": doc.get("title", ""),
                "published": doc.get("published", ""),
            },
            company_view(profile),
            thread_id=f"{doc['doc_id']}-{profile['id']}",
            variant=variant,
        )

        run = rec.last_run
        ended = outcome(state)
        tally[ended] += 1
        brief_text = state.get("brief", "")
        with decisions.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    decision_record(doc, state, ended, run, profile, crew=args.crew),
                    ensure_ascii=False,
                )
            )
            fh.write("\n")

        if ended != "awaiting_approval":
            why = (state.get("triage") or {}).get("why") or state.get("error") or ""
            print(f"  {ended:<18} {doc['doc_id']:<17} {why[:60]}")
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
                source=doc.get("source") or "",
                language=doc.get("language") or "",
                sha256=doc.get("sha256"),
                profile_version=profile.get("version"),
            )
        )
        print(f"  {'filed ' + pending.id:<18} {doc['doc_id']:<17} {brief_text[:60]}")

    tracing.flush()
    counts = approvals.counts()
    print("\n" + "  ".join(f"{k} {v}" for k, v in sorted(tally.items())))
    print(f"queue: {counts['pending']} pending, {counts['total']} total")
    print(f"traces: {args.runs}   decisions: {args.decisions}")
    print("\nReview them:  make approvals   then open http://127.0.0.1:8000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
