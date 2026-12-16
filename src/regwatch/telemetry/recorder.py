"""The recording API the agent calls.

Usage is deliberately small, because instrumentation that is awkward to write
stops being written:

    rec = Recorder(JsonlSink("runs.jsonl"))

    with rec.run("eurlex-2026-11-29", variant="baseline"):
        with rec.step("triage", StepKind.LLM, model="haiku") as st:
            reply = call_model(...)
            st.usage(tokens_in=reply.input_tokens, tokens_out=reply.output_tokens)

Cost is derived from the usage numbers and the price table, never passed in by
the caller. A step that raises is recorded as failed and the exception is
re-raised, so a crash still leaves a trace behind.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Protocol

from .models import RunRecord, Status, StepKind, StepRecord, _now
from .pricing import cost_usd


class Sink(Protocol):
    """Where finished runs go."""

    def write(self, run: RunRecord) -> None: ...


class JsonlSink:
    """One JSON object per line. Append-only, process-safe, trivial to grep.

    Good enough for the whole project: six weeks of runs is a file you can read
    with pandas. Postgres can come later without changing any calling code.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, run: RunRecord) -> None:
        line = json.dumps(run.to_dict(), ensure_ascii=False)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()
                os.fsync(fh.fileno())


class MemorySink:
    """For tests and for the eval harness, which wants the runs in hand."""

    def __init__(self) -> None:
        self.runs: list[RunRecord] = []

    def write(self, run: RunRecord) -> None:
        self.runs.append(run)


class _StepHandle:
    """Handed to the caller inside a `step` block, to report usage."""

    def __init__(self, record: StepRecord):
        self._record = record

    def usage(
        self,
        *,
        tokens_in: int = 0,
        tokens_out: int = 0,
        cache_write_tokens: int = 0,
        cache_read_tokens: int = 0,
        model: str | None = None,
    ) -> None:
        """Add token usage. Safe to call more than once; values accumulate."""
        r = self._record
        if model:
            r.model = model
        r.tokens_in += tokens_in
        r.tokens_out += tokens_out
        r.cache_write_tokens += cache_write_tokens
        r.cache_read_tokens += cache_read_tokens
        if r.model:
            r.cost_usd = cost_usd(
                r.model,
                tokens_in=r.tokens_in,
                tokens_out=r.tokens_out,
                cache_write_tokens=r.cache_write_tokens,
                cache_read_tokens=r.cache_read_tokens,
            )

    def charge(self, usd: float, **meta: Any) -> None:
        """Add a cost that is not priced per token, such as a rerank call billed
        per search unit. Use it on a step without `usage()`: `usage()` recomputes
        the cost from the token counts, which would drop this."""
        self._record.cost_usd += usd
        self._record.meta.update(meta)

    def note(self, **meta: Any) -> None:
        self._record.meta.update(meta)

    def reject(self, reason: str) -> None:
        """A guardrail stopped this step. Not a crash, but not a success."""
        self._record.status = Status.REJECTED
        self._record.error = reason


_current: ContextVar[RunRecord | None] = ContextVar("regwatch_run", default=None)


class NoActiveRunError(RuntimeError):
    pass


class Recorder:
    def __init__(self, sink: Sink | None = None):
        self.sink = sink or MemorySink()
        #: The most recently finished run, whichever sink it went to. Callers
        #: that need a run's cost or latency read it here rather than reaching
        #: into a sink, which a JSONL sink cannot answer.
        self.last_run: RunRecord | None = None

    @property
    def current(self) -> RunRecord:
        run = _current.get()
        if run is None:
            raise NoActiveRunError("No active run — wrap the work in `with rec.run(...)`.")
        return run

    @contextmanager
    def run(self, task_id: str, *, variant: str = "baseline", **meta: Any) -> Iterator[RunRecord]:
        record = RunRecord(task_id=task_id, variant=variant, meta=dict(meta))
        token = _current.set(record)
        try:
            yield record
        except Exception as exc:
            record.status = Status.FAILED
            record.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record.ended_at = _now()
            _current.reset(token)
            self.last_run = record
            self.sink.write(record)

    @contextmanager
    def step(
        self,
        name: str,
        kind: StepKind = StepKind.LLM,
        *,
        model: str | None = None,
        attempt: int = 1,
        **meta: Any,
    ) -> Iterator[_StepHandle]:
        record = StepRecord(name=name, kind=kind, model=model, attempt=attempt, meta=dict(meta))
        run = self.current
        run.steps.append(record)
        try:
            yield _StepHandle(record)
        except Exception as exc:
            record.status = Status.FAILED
            record.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record.ended_at = _now()


def load_runs(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL run file back. Skips blank lines; raises on corrupt ones."""
    out: list[dict[str, Any]] = []
    p = Path(path)
    if not p.exists():
        return out
    for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{p}:{n} is not valid JSON: {exc}") from exc
    return out
