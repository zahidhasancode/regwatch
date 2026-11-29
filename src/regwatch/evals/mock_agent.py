"""A deterministic stand-in for the real agent.

It exists so the measurement loop can be proven on day one, and so CI can run the
whole harness with no API key, no network and no database. It also gives the
ablation machinery something to compare before there is anything real to ablate.

It is not a simulation of quality. The numbers it produces are meaningless; only
the plumbing they travel through is being tested.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any

from ..telemetry import Recorder, StepKind


def _stable_unit(*parts: str) -> float:
    """A stable pseudo-random number in [0, 1) from the inputs, so the same task
    under the same variant always behaves the same way."""
    digest = hashlib.sha256("|".join(parts).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def make_mock_agent(
    *,
    variant: str = "baseline",
    accuracy: float = 0.8,
    self_correct: bool = True,
    triage_model: str = "haiku",
    draft_model: str = "sonnet",
    work_ms: float = 0.0,
):
    """Build a mock agent. Lower `accuracy` or turn off `self_correct` to produce
    a variant worth comparing against the baseline."""

    def agent(task_input: dict[str, Any], rec: Recorder) -> dict[str, Any]:
        doc_id = str(task_input.get("document_id", "unknown"))
        roll = _stable_unit(variant, doc_id)

        with rec.step("triage", StepKind.LLM, model=triage_model) as st:
            if work_ms:
                time.sleep(work_ms / 1000.0)
            st.usage(tokens_in=1200, tokens_out=40)
            st.note(doc_id=doc_id)

        with rec.step("retrieve", StepKind.RETRIEVAL) as st:
            st.note(hits=3)

        correct = roll < accuracy

        if not correct and self_correct:
            # A second pass recovers some of the errors, at the cost of a retry.
            with rec.step("draft", StepKind.LLM, model=draft_model, attempt=2) as st:
                st.usage(tokens_in=2400, tokens_out=300)
            correct = _stable_unit(variant, doc_id, "retry") < 0.5
        else:
            with rec.step("draft", StepKind.LLM, model=draft_model) as st:
                st.usage(tokens_in=2400, tokens_out=300)

        truth = bool(task_input.get("company", {}).get("uses_ai", True))
        expected_relevant = "fishing" not in str(task_input.get("title", "")).lower() and truth
        relevant = expected_relevant if correct else (not expected_relevant)

        return {
            "relevant": relevant,
            "citations": [doc_id] if relevant else [],
            "brief": f"Placeholder brief for {doc_id}.",
            "source_text": [str(task_input.get("text", ""))],
        }

    return agent
