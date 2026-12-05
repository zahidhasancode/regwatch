"""Pending briefs and the decisions people make about them.

The agent stops at the approval node and has no way to deliver anything. This
is where it waits, and where a person's decision is recorded.

Every decision is stored with who made it, when, and against which exact brief
and citations. That record is the audit trail: if a client later asks why they
were told something, the answer has to be reconstructable, and "the agent said
so" is not an answer.

Decisions are **append-only**. Changing your mind writes a new decision and
keeps the old one, because a reviewer who silently flips an approval leaves no
trace of having done so.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

Decision = Literal["approved", "rejected"]
Status = Literal["pending", "approved", "rejected"]


def _now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class Review:
    decision: Decision
    by: str
    at: str = field(default_factory=_now)
    note: str = ""
    #: Why a brief was rejected, as a slug (see regwatch/evals/feedback.py).
    reason: str = ""
    #: What the decision did to the golden set, so the brief's own record
    #: shows whether its label was kept.
    golden: str = ""


@dataclass
class PendingBrief:
    """One brief awaiting a human.

    Carries the evidence that produced it — the specialist votes, the
    citations, the critic's objections — because a decision made without the
    evidence is a rubber stamp.
    """

    document_id: str
    title: str
    brief: str
    citations: list[str] = field(default_factory=list)
    why: str = ""
    company: str = ""
    published: str = ""
    verdict: dict[str, Any] = field(default_factory=dict)
    critique: dict[str, Any] = field(default_factory=dict)
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    thread_id: str = ""
    #: The document the brief was made from, exactly: a label made from this
    #: brief is recorded against these bytes and this version of the profile.
    source: str = ""
    language: str = ""
    sha256: str | None = None
    profile_version: int | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: str = field(default_factory=_now)
    status: Status = "pending"
    reviews: list[dict[str, Any]] = field(default_factory=list)

    @property
    def disagreed(self) -> bool:
        return bool(self.verdict.get("disagreed"))

    @property
    def has_objections(self) -> bool:
        return bool(self.critique) and self.critique.get("sound") is False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PendingBrief:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


class ApprovalStore:
    """JSON files on disk, one per brief.

    Deliberately not a database. There is nothing here a database would do
    better at this scale, and the whole queue is readable with `cat`. Moving to
    Postgres later changes this class and nothing that calls it.
    """

    def __init__(self, root: str | Path = "approvals"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, brief_id: str) -> Path:
        # Reject rather than sanitise. Stripping "../" down to something safe
        # still silently changes which file is addressed, so two ids could
        # collide and a caller could be handed someone else's brief. Ids are
        # generated here, so one that does not conform means a bug upstream.
        if not brief_id or not all(c.isalnum() or c in "-_" for c in brief_id):
            raise ValueError(
                f"unusable brief id {brief_id!r}: expected letters, digits, '-' or '_'"
            )
        return self.root / f"{brief_id}.json"

    def put(self, brief: PendingBrief) -> PendingBrief:
        tmp = self._path(brief.id).with_suffix(".tmp")
        tmp.write_text(json.dumps(brief.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._path(brief.id))
        return brief

    def get(self, brief_id: str) -> PendingBrief | None:
        path = self._path(brief_id)
        if not path.exists():
            return None
        return PendingBrief.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def list(self, *, status: Status | None = None) -> list[PendingBrief]:
        out: list[PendingBrief] = []
        for path in sorted(self.root.glob("*.json")):
            try:
                brief = PendingBrief.from_dict(json.loads(path.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, TypeError):
                continue
            if status is None or brief.status == status:
                out.append(brief)
        out.sort(key=lambda b: b.created_at, reverse=True)
        return out

    def decide(
        self,
        brief_id: str,
        decision: Decision,
        *,
        by: str,
        note: str = "",
        reason: str = "",
        golden: str = "",
    ) -> PendingBrief | None:
        """Record a decision. Append-only: the previous one is kept."""
        brief = self.get(brief_id)
        if brief is None:
            return None
        brief.reviews.append(
            asdict(Review(decision=decision, by=by, note=note, reason=reason, golden=golden))
        )
        brief.status = decision
        return self.put(brief)

    def counts(self) -> dict[str, int]:
        briefs = self.list()
        return {
            "total": len(briefs),
            "pending": sum(1 for b in briefs if b.status == "pending"),
            "approved": sum(1 for b in briefs if b.status == "approved"),
            "rejected": sum(1 for b in briefs if b.status == "rejected"),
        }
