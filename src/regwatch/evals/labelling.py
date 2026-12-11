"""The logic behind the labelling tool, kept separate from the terminal UI so it
can be tested.

A golden set is the most valuable thing in this project and the easiest to
corrupt. The rules this module enforces:

* **Append, never silently overwrite.** Re-labelling an existing document
  requires an explicit decision, and the previous label is kept in history.
* **Record provenance.** Who labelled it, when, against which profile, and
  against which exact bytes (the sha256). A label made against one version of a
  document says nothing about a later amendment.
* **Save after every decision.** An hour of judgement must not depend on a
  clean exit.
* **"Unsure" is a real answer.** Forcing a binary on a genuinely borderline
  document produces a label that is worse than no label. Unsure items are kept
  out of the scored set and listed for a second pass.
* **One profile per file.** A label means "relevant to this company"; mixing
  two companies' labels in one file makes every rate drawn from it meaningless.
* **Label blind.** The queue drawn from a run never carries the agent's
  decision, so the labeller cannot be anchored by it. See `run_queue`.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import random
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

#: The default seed for drawing the queue from a run: the date of the first
#: real run, so the order can be reproduced from the decisions file alone.
DEFAULT_SEED = 20261205

#: The fields a queue item may carry. Everything the agent concluded
#: (outcome, triage, findings, verdict, brief) is left behind on purpose.
QUEUE_FIELDS = ("doc_id", "source", "title", "published", "sha256")


class ProfileMismatch(ValueError):
    """The golden set holds labels for a different company profile."""


@dataclass
class Label:
    doc_id: str
    relevant: bool | None  # None means unsure
    reason: str = ""
    must_cite: str | None = None
    labelled_by: str = "unknown"
    labelled_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    sha256: str | None = None
    seconds_spent: float | None = None
    #: The version of the profile the label was made against.
    profile_version: int | None = None
    #: Where the label came from: "label.py" or "approval-queue".
    origin: str = "label.py"
    #: For a rejected brief: why the agent was wrong, as a short slug.
    failure: str | None = None
    #: The passages a correct answer needs, as "<doc_id> <heading>": what
    #: retrieval recall is scored against. Only for a relevant document.
    relevant_citations: list[str] = field(default_factory=list)
    #: Anything else worth keeping: the queue position and seed, a brief id.
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class GoldenSet:
    """A golden set file, loaded for editing."""

    path: Path
    profile_id: str
    tasks: list[dict[str, Any]] = field(default_factory=list)
    version: int = SCHEMA_VERSION

    # ------------------------------------------------------------------ io

    @classmethod
    def load(cls, path: str | Path, *, profile_id: str) -> GoldenSet:
        """Load for editing. Refuses a file that holds another profile's labels.

        On 2026-12-05 a labelling session was nearly run against the wrong
        profile; this is what stops one file collecting two companies' labels.
        """
        p = Path(path)
        if not p.exists():
            return cls(path=p, profile_id=profile_id)
        raw = json.loads(p.read_text(encoding="utf-8"))
        tasks = raw["tasks"] if isinstance(raw, dict) else list(raw)
        held = file_profiles(raw)
        if held and held != {profile_id}:
            raise ProfileMismatch(
                f"{p} holds labels for {', '.join(sorted(held))}, not {profile_id}. "
                "Label into a separate file (--golden) rather than mixing companies."
            )
        return cls(
            path=p,
            profile_id=profile_id,
            tasks=tasks,
            version=raw.get("version", SCHEMA_VERSION) if isinstance(raw, dict) else SCHEMA_VERSION,
        )

    def save(self) -> None:
        """Atomic write: a crash mid-save must not truncate the file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "version": self.version,
            "profile": self.profile_id,
            "updated": datetime.now(UTC).isoformat(),
            "counts": self.counts(),
            "tasks": self.tasks,
        }
        if self.path.exists():
            # Keep the file's own explanatory comment across saves.
            try:
                comment = json.loads(self.path.read_text(encoding="utf-8")).get("_comment")
            except (json.JSONDecodeError, AttributeError):
                comment = None
            if comment:
                payload = {"_comment": comment, **payload}
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        lock = self.path.with_suffix(self.path.suffix + ".lock")
        lock.parent.mkdir(parents=True, exist_ok=True)
        with lock.open("w") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def record(self, **upsert_kwargs: Any) -> str:
        """Upsert one label and save, safely alongside another writer.

        The labeller and the approval queue write the same file. Each used to
        hold its own copy in memory and save the whole of it, so whichever
        saved second silently erased the other's new labels. This takes a
        lock, re-reads the file, applies the one change, and saves.
        """
        with self._locked():
            fresh = GoldenSet.load(self.path, profile_id=self.profile_id)
            action = fresh.upsert(**upsert_kwargs)
            fresh.save()
            self.tasks = fresh.tasks
            self.version = fresh.version
        return action

    # --------------------------------------------------------------- queries

    def by_doc_id(self) -> dict[str, dict[str, Any]]:
        return {t["input"]["document_id"]: t for t in self.tasks if "input" in t}

    def is_labelled(self, doc_id: str) -> bool:
        return doc_id in self.by_doc_id()

    def counts(self) -> dict[str, int]:
        relevant = unsure = 0
        for t in self.tasks:
            want = t.get("expected", {}).get("relevant")
            if want is None:
                unsure += 1
            elif want:
                relevant += 1
        return {
            "total": len(self.tasks),
            "relevant": relevant,
            "not_relevant": len(self.tasks) - relevant - unsure,
            "unsure": unsure,
        }

    def unsure_ids(self) -> list[str]:
        return [
            t["input"]["document_id"]
            for t in self.tasks
            if t.get("expected", {}).get("relevant") is None
        ]

    # ---------------------------------------------------------------- update

    def upsert(
        self,
        *,
        doc_id: str,
        title: str,
        published: date | str,
        source: str,
        language: str,
        profile: dict[str, Any],
        label: Label,
        sha256: str | None = None,
    ) -> str:
        """Add or replace one task. Returns "added" or "replaced".

        A replacement keeps the superseded label in `history`, so a change of
        mind is visible rather than silent.
        """
        published_s = published.isoformat() if isinstance(published, date) else str(published)

        expected: dict[str, Any] = {"relevant": label.relevant}
        if label.relevant and label.must_cite:
            expected["must_cite"] = label.must_cite
        if label.relevant and label.relevant_citations:
            expected["relevant_citations"] = list(label.relevant_citations)

        # An unsure item is kept but not scored: no grader can be fair to it.
        grader: Any
        if label.relevant is None:
            grader = "relevance_decision"
        elif label.relevant and label.must_cite:
            grader = {"all_of": ["relevance_decision", "cites_sources"]}
        else:
            grader = "relevance_decision"

        task = {
            "id": f"{source}-{doc_id}",
            "tags": [source, language, f"profile:{self.profile_id}"]
            + (["unsure"] if label.relevant is None else []),
            "input": {
                "document_id": doc_id,
                "title": title,
                "source": source,
                "language": language,
                "published": published_s,
                "sha256": sha256 or label.sha256,
                "company": profile,
            },
            "expected": expected,
            "grader": grader,
            "provenance": {
                "labelled_by": label.labelled_by,
                "labelled_at": label.labelled_at,
                "profile": self.profile_id,
                "profile_version": label.profile_version,
                "sha256": sha256 or label.sha256,
                "origin": label.origin,
                "reason": label.reason,
                "seconds_spent": label.seconds_spent,
                **({"failure": label.failure} if label.failure else {}),
                **label.extra,
            },
        }

        existing = self.by_doc_id().get(doc_id)
        if existing is None:
            self.tasks.append(task)
            return "added"

        history = existing.get("history", [])
        history.append(
            {
                "expected": existing.get("expected"),
                "provenance": existing.get("provenance"),
            }
        )
        task["history"] = history
        self.tasks[self.tasks.index(existing)] = task
        return "replaced"


def article_choices(chunks: Iterable[Any]) -> list[str]:
    """A document's distinct headings, in order: the passages a label can name.

    A long article cut into several chunks appears once; matching a heading
    matches any of its pieces. The preamble is a choice too, since in a BOE
    resolution it can be where the rule is.
    """
    seen: set[str] = set()
    out: list[str] = []
    for chunk in chunks:
        heading = getattr(chunk, "heading", "") or ""
        if heading and heading not in seen:
            seen.add(heading)
            out.append(heading)
    return out


def parse_picks(answer: str, n: int) -> list[int]:
    """`"2, 4-6"` -> `[2, 4, 5, 6]`: 1-based picks out of `n`, in the order
    given, without repeats. Raises ValueError on anything else."""
    picks: list[int] = []
    for part in answer.replace(" ", "").split(","):
        if not part:
            continue
        lo, sep, hi = part.partition("-")
        if not lo.isdigit() or (sep and not hi.isdigit()):
            raise ValueError(f"not a number or range: {part!r}")
        first, last = int(lo), int(hi) if sep else int(lo)
        if not 1 <= first <= last <= n:
            raise ValueError(f"{part!r} is outside 1-{n}")
        picks.extend(i for i in range(first, last + 1) if i not in picks)
    return picks


def pending_documents(
    candidates: list[dict[str, Any]], golden: GoldenSet, *, relabel: bool = False
) -> list[dict[str, Any]]:
    """Documents still needing a decision, newest first.

    Unsure items come back round — they are the ones worth a second look.
    """
    if relabel:
        pending = list(candidates)
    else:
        unsure = set(golden.unsure_ids())
        pending = [
            c for c in candidates if not golden.is_labelled(c["doc_id"]) or c["doc_id"] in unsure
        ]
    return sorted(pending, key=lambda c: str(c.get("published", "")), reverse=True)


def file_profiles(raw: Any) -> set[str]:
    """The profiles a golden-set file holds real labels for.

    Placeholder tasks belong to no profile, so a file holding only those can be
    claimed by whichever profile labels first.
    """
    held: set[str] = set()
    if isinstance(raw, dict) and raw.get("profile"):
        held.add(str(raw["profile"]))
    tasks = raw.get("tasks", []) if isinstance(raw, dict) else list(raw)
    for t in tasks:
        if "placeholder" in t.get("tags", []):
            continue
        prof = (t.get("provenance") or {}).get("profile")
        if prof:
            held.add(str(prof))
    return held


# ------------------------------------------------------------ the run queue


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_decisions(path: str | Path) -> list[dict[str, Any]]:
    """The agent's per-document records from a run (`runs/decisions.jsonl`).

    A document decided twice keeps its last record: a re-run appends.
    """
    latest: dict[str, dict[str, Any]] = {}
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rec = json.loads(line)
                latest[rec["document_id"]] = rec
    return list(latest.values())


def kept_by_triage(record: dict[str, Any]) -> bool:
    """Did the document get past triage? Everything not triaged out did."""
    return record.get("outcome") != "triaged_out"


def run_queue(
    decisions: Iterable[dict[str, Any]], *, profile_id: str, seed: int = DEFAULT_SEED
) -> list[dict[str, Any]]:
    """The order in which to label one run's documents, blind.

    Two groups matter. The documents that got past triage are where the agent
    made a real call, so they all come early. The documents triage dropped are
    where a missed obligation would hide, so a random sample of them is needed
    to measure recall at all: labelling only what the agent kept can find
    false positives but never a false negative.

    1. Every kept document, plus as many dropped ones drawn at random, are
       shuffled together into a first block. Putting the kept ones first, in
       a group, would tell the labeller which the agent kept, which is the
       anchoring the blind queue exists to prevent.
    2. The rest of the dropped documents follow in the same random order.

    The draw: dropped documents sorted by id, shuffled with
    `random.Random(seed)`; the first block is then shuffled with the same
    generator. The same decisions file and seed give the same queue.

    Each item carries only `QUEUE_FIELDS` and its 1-based `position`: no
    outcome, triage reason, verdict or brief.
    """
    rows = [d for d in decisions if d.get("company") == profile_id]
    if not rows:
        raise ValueError(f"no decisions for profile {profile_id!r} in this run")

    kept = sorted((d for d in rows if kept_by_triage(d)), key=lambda d: d["document_id"])
    dropped = sorted((d for d in rows if not kept_by_triage(d)), key=lambda d: d["document_id"])

    rng = random.Random(seed)
    rng.shuffle(dropped)
    first = kept + dropped[: len(kept)]
    rng.shuffle(first)
    ordered = first + dropped[len(kept) :]

    out = []
    for i, d in enumerate(ordered, start=1):
        item = {k: d.get(k) for k in QUEUE_FIELDS if k != "doc_id"}
        item["doc_id"] = d["document_id"]
        item["position"] = i
        out.append(item)
    return out


def pending_in_order(queue: list[dict[str, Any]], golden: GoldenSet) -> list[dict[str, Any]]:
    """The queue minus what is already decided, order kept. Unsure items stay."""
    unsure = set(golden.unsure_ids())
    return [q for q in queue if not golden.is_labelled(q["doc_id"]) or q["doc_id"] in unsure]
