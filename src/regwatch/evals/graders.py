"""Graders decide whether a run passed. The agent never grades itself.

Each grader returns `(passed, failure_kind)`. `failure_kind` is what feeds the
failure taxonomy, so it is a short stable slug — the point is to be able to say
"38% of failures are `missing_citation`" and then go and fix that one thing.

Graders are deliberately boring and deterministic where possible. An LLM judge is
available for the parts that genuinely need judgement, but it has to be
calibrated against human labels before its verdicts are trusted; see docs/EVAL.md.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, Protocol

Verdict = tuple[bool, str | None]


class Grader(Protocol):
    def __call__(self, task: dict[str, Any], result: dict[str, Any]) -> Verdict: ...


def exact_match(field: str = "answer") -> Grader:
    def grade(task, result):
        want = task.get("expected", {}).get(field)
        got = result.get(field)
        if want is None:
            return False, "no_expected_value"
        if got is None:
            return False, "no_answer"
        return (True, None) if str(got).strip() == str(want).strip() else (False, "wrong_answer")

    return grade


def relevance_decision() -> Grader:
    """Did the agent make the right keep/discard call on a regulatory change?

    The most common decision in this system, and the cheapest to grade: the
    golden set stores a boolean, so this needs no model.
    """

    def grade(task, result):
        want = task.get("expected", {}).get("relevant")
        got = result.get("relevant")
        ended = result.get("outcome")
        if want is None:
            return False, "no_expected_value"
        if got is None:
            return False, ended if ended == "budget_exceeded" else "no_decision"
        if bool(got) == bool(want):
            return True, None
        if got:
            return False, "false_positive"
        # A miss, split by where it happened when the agent says so: each
        # stage has a different fix, and "false_negative" alone names none.
        return False, MISSED_AT.get(ended, "false_negative")

    return grade


#: Where a relevant document was lost, by the graph's outcome.
MISSED_AT = {
    "triaged_out": "false_negative:triage",
    "not_relevant": "false_negative:assess",
    "dropped_ungrounded": "dropped_ungrounded",
}


def cites_sources(min_citations: int = 1, must_include: str | None = None) -> Grader:
    """Every factual claim has to trace to a source document.

    `must_include` checks that a specific document id appears, which is how the
    golden set pins "this change should have been cited, not that one".
    """

    def grade(task, result):
        citations = result.get("citations") or []
        if len(citations) < min_citations:
            return False, "missing_citation"
        expected = must_include or task.get("expected", {}).get("must_cite")
        if expected and not any(expected in str(c) for c in citations):
            return False, "wrong_citation"
        return True, None

    return grade


def no_ungrounded_claims(text_field: str = "brief") -> Grader:
    """Catch the specific hallucination this system is prone to: an invented
    article or regulation number that is not in any cited source."""

    pattern = re.compile(r"\b(?:Article|Artículo|Art\.)\s*(\d+[a-z]?)", re.IGNORECASE)

    def grade(task, result):
        text = result.get(text_field) or ""
        sources = " ".join(str(c) for c in (result.get("citations") or []))
        sources += " " + " ".join(str(s) for s in (result.get("source_text") or []))
        claimed = set(pattern.findall(text))
        supported = set(pattern.findall(sources))
        invented = claimed - supported
        if invented:
            return False, "ungrounded_article_reference"
        return True, None

    return grade


def all_of(*graders: Grader) -> Grader:
    """Pass only if every grader passes. Reports the first failure kind, so the
    taxonomy stays single-cause and countable."""

    def grade(task, result):
        for g in graders:
            ok, kind = g(task, result)
            if not ok:
                return False, kind
        return True, None

    return grade


REGISTRY: dict[str, Callable[..., Grader]] = {
    "exact_match": exact_match,
    "relevance_decision": relevance_decision,
    "cites_sources": cites_sources,
    "no_ungrounded_claims": no_ungrounded_claims,
}


def build(spec: dict[str, Any] | str) -> Grader:
    """Build a grader from its golden-set spec.

    "relevance_decision"
    {"name": "cites_sources", "args": {"min_citations": 2}}
    {"all_of": ["relevance_decision", "cites_sources"]}
    """
    if isinstance(spec, str):
        return REGISTRY[spec]()
    if "all_of" in spec:
        return all_of(*(build(s) for s in spec["all_of"]))
    name = spec["name"]
    if name not in REGISTRY:
        raise KeyError(f"Unknown grader {name!r}. Known: {sorted(REGISTRY)}")
    return REGISTRY[name](**spec.get("args", {}))
