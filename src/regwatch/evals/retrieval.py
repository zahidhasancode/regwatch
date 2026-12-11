"""Retrieval quality per variant: recall@k and MRR against labelled passages,
with latency and cost per query from the same telemetry the agent uses.

**Labels.** A golden-set task becomes a retrieval task when its `expected`
names the passages a correct answer needs:

    "expected": {
        "relevant": true,
        "relevant_citations": ["32024R1689 Article 50", "32024R1689"]
    }

An entry with a heading ("<doc_id> Article 50") must match a hit's citation; a
bare document id is matched by any chunk of that document. The query is
`input.query` if present, else the document title, which is what the agent
searches with. Filters are `input.retrieval_filters` if present, else the
agent's own scope, the task's `document_id`. Tasks without
`relevant_citations` are skipped and counted, never guessed at.

Only the owner writes these labels. A set an AI labelled would measure the
AI's agreement with itself.

**Metrics.** Recall@k is the share of a task's expected citations found in the
top k hits, averaged over tasks. Recall@k is the ceiling on everything
downstream: a passage that is not retrieved cannot be cited, however good the
prompt. MRR is the mean of 1/rank of the first hit matching any expected
citation, 0 when none is retrieved. Every figure is reported with its n.

**Strictness.** Variants are built with `strict=True`. One that cannot run as
itself (no index, no extra, no credentials, a failed call) is reported as
unavailable, never measured on BM25's results under its own name.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

from ..corpus import Corpus, SearchHit
from ..metrics import percentile
from ..telemetry import MemorySink, Recorder, StepKind
from .harness import AgentFn, Task, run_suite

DEFAULT_KS = (1, 3, 5, 10)


@dataclass
class RetrievalTask:
    id: str
    query: str
    relevant: list[str] = field(default_factory=list)
    filters: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)

    @property
    def labelled(self) -> bool:
        return bool(self.relevant)


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def matches(hit: SearchHit, expected: str) -> bool:
    """Does this hit satisfy one expected citation?"""
    want = _norm(expected)
    if " " not in want:
        return hit.doc_id.lower() == want
    return _norm(hit.citation()) == want


def recall_at_k(hits: Sequence[SearchHit], expected: Sequence[str], k: int) -> float:
    if not expected:
        raise ValueError("recall is undefined for a task with no expected citations")
    top = hits[:k]
    found = sum(1 for e in expected if any(matches(h, e) for h in top))
    return found / len(expected)


def reciprocal_rank(hits: Sequence[SearchHit], expected: Sequence[str]) -> float:
    for rank, hit in enumerate(hits, start=1):
        if any(matches(hit, e) for e in expected):
            return 1.0 / rank
    return 0.0


# ------------------------------------------------------------------ tasks


def task_from_golden(raw: dict[str, Any]) -> RetrievalTask:
    inp = raw.get("input", {})
    expected = raw.get("expected", {})
    filters = inp.get("retrieval_filters")
    if filters is None:
        filters = {"doc_id": inp["document_id"]} if inp.get("document_id") else {}
    return RetrievalTask(
        id=raw["id"],
        query=inp.get("query") or inp.get("title") or "",
        relevant=list(expected.get("relevant_citations") or []),
        filters=dict(filters),
        tags=list(raw.get("tags", [])),
    )


def load_retrieval_tasks(path: str | Path) -> list[RetrievalTask]:
    """Every golden-set task as a retrieval task; unlabelled ones included, so
    the report can say how many there were."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw["tasks"] if isinstance(raw, dict) else raw
    return [task_from_golden(t) for t in items]


def agent_queries(corpus: Corpus) -> list[RetrievalTask]:
    """The query the agent makes for each document in the corpus: its title,
    scoped to it. Unlabelled, so good for latency and cost, never for recall."""
    return [
        RetrievalTask(
            id=d["doc_id"],
            query=d.get("title") or d["doc_id"],
            filters={"doc_id": d["doc_id"]},
            tags=[d.get("source") or ""],
        )
        for d in corpus.documents(limit=10**9)
    ]


def sample_queries(tasks: Sequence[RetrievalTask], n: int, *, seed: int = 0) -> list[RetrievalTask]:
    """Up to `n` tasks, spread evenly across sources (the first tag) and
    reproducible: the same tasks and seed give the same sample, whatever order
    they came in. Paid calls scale with queries, so a measurement over a large
    corpus runs on a sample, and the report says so."""
    if n < 0:
        raise ValueError("n must be >= 0")
    if n >= len(tasks):
        return list(tasks)
    groups: dict[str, list[RetrievalTask]] = defaultdict(list)
    for task in sorted(tasks, key=lambda t: t.id):
        groups[task.tags[0] if task.tags else ""].append(task)
    rng = random.Random(seed)
    queues = []
    for key in sorted(groups):
        rng.shuffle(groups[key])
        queues.append(groups[key])
    picked: list[RetrievalTask] = []
    while len(picked) < n:
        for queue in queues:
            if queue and len(picked) < n:
                picked.append(queue.pop(0))
    return picked


# ----------------------------------------------------------------- report


@dataclass
class VariantReport:
    variant: str
    status: str = "ok"  # "ok" | "unavailable"
    reason: str | None = None
    n_queries: int = 0
    n_labelled: int = 0
    recall_at_k: dict[int, float] | None = None
    mrr: float | None = None
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    cost_total_usd: float | None = None
    cost_mean_usd: float | None = None
    config: dict[str, Any] = field(default_factory=dict)
    end_to_end: dict[str, Any] | None = None
    end_to_end_note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        def r(x: float | None, nd: int) -> float | None:
            return None if x is None else round(x, nd)

        return {
            "variant": self.variant,
            "status": self.status,
            "reason": self.reason,
            "n_queries": self.n_queries,
            "n_labelled": self.n_labelled,
            "recall_at_k": (
                None
                if self.recall_at_k is None
                else {str(k): round(v, 4) for k, v in self.recall_at_k.items()}
            ),
            "mrr": r(self.mrr, 4),
            "latency_p50_ms": r(self.latency_p50_ms, 2),
            "latency_p95_ms": r(self.latency_p95_ms, 2),
            "cost_total_usd": r(self.cost_total_usd, 6),
            "cost_mean_usd": r(self.cost_mean_usd, 8),
            "config": self.config,
            # Task success, latency and cost per document, from the agent run
            # with this retriever. None until a real agent is wired in.
            "end_to_end": self.end_to_end,
            "end_to_end_note": self.end_to_end_note,
        }


def run_retrieval_suite(
    retriever: Any,
    tasks: Sequence[RetrievalTask],
    *,
    variant: str,
    ks: Sequence[int] = DEFAULT_KS,
) -> VariantReport:
    """Run every task's query once. Recall and MRR come from the labelled
    tasks only; latency and cost from all of them."""
    sink = MemorySink()
    rec = Recorder(sink)
    limit = max(ks)
    recalls: dict[int, list[float]] = {k: [] for k in ks}
    rrs: list[float] = []

    for task in tasks:
        with rec.run(task.id, variant=f"retrieval:{variant}"):
            with rec.step("retrieve", StepKind.RETRIEVAL) as step:
                hits = retriever.search(task.query, limit=limit, **task.filters)
                step.note(hits=len(hits))
        if task.labelled:
            for k in ks:
                recalls[k].append(recall_at_k(hits, task.relevant, k))
            rrs.append(reciprocal_rank(hits, task.relevant))

    runs = sink.runs
    latencies = [r.latency_ms for r in runs]
    costs = [r.cost_usd for r in runs]
    describe = getattr(retriever, "describe", None)
    return VariantReport(
        variant=variant,
        n_queries=len(runs),
        n_labelled=len(rrs),
        recall_at_k={k: mean(v) for k, v in recalls.items()} if rrs else None,
        mrr=mean(rrs) if rrs else None,
        latency_p50_ms=percentile(latencies, 50) if runs else None,
        latency_p95_ms=percentile(latencies, 95) if runs else None,
        cost_total_usd=sum(costs) if runs else None,
        cost_mean_usd=mean(costs) if runs else None,
        config=describe() if callable(describe) else {},
    )


def run_variants(
    corpus: Corpus,
    tasks: Sequence[RetrievalTask],
    variants: Sequence[str],
    *,
    make: Callable[..., Any],
    ks: Sequence[int] = DEFAULT_KS,
    agent_factory: Callable[[Any], AgentFn] | None = None,
    agent_tasks: Sequence[Task] = (),
) -> list[VariantReport]:
    """Each variant, built strictly, over the same tasks.

    `make(name, corpus, strict=True)` builds a variant (normally
    `build_retriever` with the index and settings bound). With an
    `agent_factory`, the golden set is also run end to end through the agent
    using that retriever, for task success, latency and cost per document.
    """
    from ..retrieval import RetrievalUnavailable

    reports = []
    for name in variants:
        try:
            retriever = make(name, corpus, strict=True)
            report = run_retrieval_suite(retriever, tasks, variant=name, ks=ks)
        except RetrievalUnavailable as exc:
            reports.append(VariantReport(variant=name, status="unavailable", reason=str(exc)))
            continue

        if agent_factory is None:
            report.end_to_end_note = (
                "not run: needs an agent that retrieves (the mock does not); "
                "pass agent_factory once the real agent is wired into the eval"
            )
        else:
            e2e = run_suite(agent_factory(retriever), agent_tasks, variant=f"retrieval:{name}")
            report.end_to_end = e2e.summary.as_row()
        reports.append(report)
    return reports


def format_table(reports: Sequence[VariantReport], ks: Sequence[int] = DEFAULT_KS) -> str:
    """A plain-text table with n beside every figure."""
    head = (
        ["variant", "status", "n"] + [f"R@{k}" for k in ks] + ["MRR", "p50 ms", "p95 ms", "$ total"]
    )
    rows = [head]
    for rep in reports:
        if rep.status != "ok":
            rows.append([rep.variant, rep.status, "-", *(["-"] * len(ks)), "-", "-", "-", "-"])
            continue
        labelled = rep.recall_at_k is not None

        def cell(value: float | None, n: int) -> str:
            return "-" if value is None else f"{value:.3f} (n={n})"

        rows.append(
            [
                rep.variant,
                rep.status,
                f"{rep.n_queries}",
                *(cell(rep.recall_at_k[k] if labelled else None, rep.n_labelled) for k in ks),
                cell(rep.mrr, rep.n_labelled),
                "-" if rep.latency_p50_ms is None else f"{rep.latency_p50_ms:.1f}",
                "-" if rep.latency_p95_ms is None else f"{rep.latency_p95_ms:.1f}",
                "-" if rep.cost_total_usd is None else f"{rep.cost_total_usd:.6f}",
            ]
        )
    widths = [max(len(row[i]) for row in rows) for i in range(len(head))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)) for row in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)
