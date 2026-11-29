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
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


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
        p = Path(path)
        if not p.exists():
            return cls(path=p, profile_id=profile_id)
        raw = json.loads(p.read_text(encoding="utf-8"))
        tasks = raw["tasks"] if isinstance(raw, dict) else list(raw)
        return cls(
            path=p,
            profile_id=profile_id,
            tasks=tasks,
            version=raw.get("version", SCHEMA_VERSION) if isinstance(raw, dict) else SCHEMA_VERSION,
        )

    def save(self) -> None:
        """Atomic write: a crash mid-save must not truncate the file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.version,
            "profile": self.profile_id,
            "updated": datetime.now(UTC).isoformat(),
            "counts": self.counts(),
            "tasks": self.tasks,
        }
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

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
                "reason": label.reason,
                "seconds_spent": label.seconds_spent,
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
