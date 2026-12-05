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
    """A stable pseudo-random number in [0, 1) from the inputs.

    Deliberately NOT keyed on the variant: every variant must face the same roll
    for the same task, so the only thing that differs between two runs of the
    suite is the policy being ablated. Keying on the variant gave each variant
    its own private luck and made the comparison meaningless.
    """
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
    truth: dict[str, bool | None] | None = None,
):
    """Build a mock agent. Lower `accuracy` or turn off `self_correct` to produce
    a variant worth comparing against the baseline.

    `truth` maps document ids to the golden labels, so the mock is right with
    probability `accuracy` against the real set, which is what makes it a fair
    test of the plumbing. Without it, a title heuristic stands in, which only
    ever suited the placeholder tasks.
    """

    def agent(task_input: dict[str, Any], rec: Recorder) -> dict[str, Any]:
        doc_id = str(task_input.get("document_id", "unknown"))
        roll = _stable_unit(doc_id)

        with rec.step("triage", StepKind.LLM, model=triage_model) as st:
            if work_ms:
                time.sleep(work_ms / 1000.0)
            st.usage(tokens_in=1200, tokens_out=40)
            st.note(doc_id=doc_id, variant=variant)

        with rec.step("retrieve", StepKind.RETRIEVAL) as st:
            st.note(hits=3)

        correct = roll < accuracy

        # The draft always happens.
        with rec.step("draft", StepKind.LLM, model=draft_model) as st:
            st.usage(tokens_in=2400, tokens_out=300)

        if not correct and self_correct:
            # Self-correction is a SECOND call on top of the draft, so it has to
            # cost extra. Modelling it as a replacement made the repair loop look
            # free, which is exactly the kind of flattering error this harness
            # exists to catch.
            with rec.step("repair", StepKind.LLM, model=draft_model, attempt=2) as st:
                st.usage(tokens_in=2800, tokens_out=300)
            correct = _stable_unit(doc_id, "retry") < 0.5

        if truth is not None and truth.get(doc_id) is not None:
            expected_relevant = bool(truth[doc_id])
        else:
            uses_ai = bool(task_input.get("company", {}).get("uses_ai", True))
            title = str(task_input.get("title", "")).lower()
            expected_relevant = "fishing" not in title and uses_ai
        relevant = expected_relevant if correct else (not expected_relevant)

        return {
            "relevant": relevant,
            "citations": [doc_id] if relevant else [],
            "brief": f"Placeholder brief for {doc_id}.",
            "source_text": [str(task_input.get("text", ""))],
        }

    return agent


def truth_from(tasks: Any) -> dict[str, bool | None]:
    """Document id to golden label, for `make_mock_agent(truth=...)`."""
    return {
        str(t.input.get("document_id")): t.expected.get("relevant")
        for t in tasks
        if t.input.get("document_id")
    }
