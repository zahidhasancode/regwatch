"""What a run records.

One `RunRecord` per agent trajectory, holding one `StepRecord` per LLM call, tool
call or retrieval. Everything the project later claims — task success, p95 latency,
cost per task, and what each component was worth — is derived from these two
objects, so they are written once at the start and not reshaped later.

`variant` is what makes ablation possible: run the same golden set with
`variant="no-self-correction"` and compare against `variant="baseline"`.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import Enum, StrEnum
from typing import Any


def _now() -> datetime:
    return datetime.now(UTC)


def _new_id() -> str:
    return uuid.uuid4().hex[:16]


class StepKind(StrEnum):
    LLM = "llm"
    TOOL = "tool"
    RETRIEVAL = "retrieval"
    HUMAN = "human"


class Status(StrEnum):
    OK = "ok"
    FAILED = "failed"
    REJECTED = "rejected"      # a guardrail stopped it — not a crash
    AWAITING_APPROVAL = "awaiting_approval"


@dataclass
class StepRecord:
    name: str
    kind: StepKind
    started_at: datetime = field(default_factory=_now)
    ended_at: datetime | None = None
    model: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    cost_usd: float = 0.0
    attempt: int = 1
    status: Status = Status.OK
    error: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def latency_ms(self) -> float:
        end = self.ended_at or _now()
        return (end - self.started_at).total_seconds() * 1000.0

    @property
    def tokens_total(self) -> int:
        return (
            self.tokens_in
            + self.tokens_out
            + self.cache_write_tokens
            + self.cache_read_tokens
        )


@dataclass
class RunRecord:
    task_id: str
    run_id: str = field(default_factory=_new_id)
    variant: str = "baseline"
    started_at: datetime = field(default_factory=_now)
    ended_at: datetime | None = None
    status: Status = Status.OK
    error: str | None = None
    steps: list[StepRecord] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def latency_ms(self) -> float:
        end = self.ended_at or _now()
        return (end - self.started_at).total_seconds() * 1000.0

    @property
    def cost_usd(self) -> float:
        return sum(s.cost_usd for s in self.steps)

    @property
    def tokens_in(self) -> int:
        return sum(s.tokens_in for s in self.steps)

    @property
    def tokens_out(self) -> int:
        return sum(s.tokens_out for s in self.steps)

    @property
    def retries(self) -> int:
        """Steps that were a second or later attempt."""
        return sum(1 for s in self.steps if s.attempt > 1)

    def steps_of(self, kind: StepKind) -> list[StepRecord]:
        return [s for s in self.steps if s.kind == kind]

    def cost_by_step(self) -> dict[str, float]:
        """Where the money went, by step name — the basis of the cost breakdown."""
        out: dict[str, float] = {}
        for s in self.steps:
            out[s.name] = out.get(s.name, 0.0) + s.cost_usd
        return out

    def latency_by_step_ms(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for s in self.steps:
            out[s.name] = out.get(s.name, 0.0) + s.latency_ms
        return out

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cost_usd"] = self.cost_usd
        d["latency_ms"] = self.latency_ms
        d["tokens_in"] = self.tokens_in
        d["tokens_out"] = self.tokens_out
        d["retries"] = self.retries
        for raw, step in zip(d["steps"], self.steps, strict=True):
            raw["latency_ms"] = step.latency_ms
        return _jsonable(d)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    return value
