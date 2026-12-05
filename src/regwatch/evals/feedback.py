"""A reviewer's decision in the approval queue becomes a golden-set entry.

docs/EVAL.md says entries come from production. This is the mechanism: the
person who approves or rejects a brief has just judged whether the document
matters to the company, so that judgement is recorded as a label, with the
same provenance the labelling tool records.

* **Approve**: the document is relevant, and the brief cited it.
* **Reject, with a reason**: the reason says what was wrong, and so what the
  label is. "Not relevant" makes it a negative; a brief that got a relevant
  document wrong is still a positive, with the failure recorded; "unsure" is
  kept and not scored.

What this source cannot do: every brief in the queue is one the agent already
judged relevant, so these entries can expose false positives but never a false
negative. Recall needs the blind sample `scripts/label.py` draws from a run.
Each entry says where it came from (`provenance.origin`), so the two can be
told apart in any report.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..profiles import company_view, load_profile
from .labelling import GoldenSet, Label, ProfileMismatch

#: Why a brief was rejected: (what the reviewer is shown, the label it makes).
REJECT_REASONS: dict[str, tuple[str, bool | None]] = {
    "not_relevant": ("Not relevant to this company", False),
    "brief_wrong": ("Relevant, but the brief misstates it", True),
    "wrong_citation": ("Relevant, but it cites the wrong source or article", True),
    "unsure": ("Not sure it is relevant", None),
}

LANGUAGE = {"boe": "spa", "eur-lex": "eng"}


def source_of(document_id: str) -> str:
    """The source a document id belongs to, for briefs filed before they
    carried it: BOE ids start "BOE-", everything else here is a CELEX number."""
    return "boe" if document_id.upper().startswith("BOE-") else "eur-lex"


@dataclass
class FeedResult:
    written: bool
    message: str


class GoldenFeed:
    """Writes one golden entry per review. Safe beside the labelling tool:
    both go through `GoldenSet.record`, which locks and re-reads the file."""

    def __init__(
        self,
        golden_path: str | Path,
        profiles_dir: str | Path,
        *,
        resolve_sha256: Callable[[str, str], str | None] | None = None,
    ):
        self.golden_path = Path(golden_path)
        self.profiles_dir = Path(profiles_dir)
        self.resolve_sha256 = resolve_sha256

    def record(
        self,
        brief: Any,
        decision: str,
        *,
        by: str,
        reason: str = "",
        note: str = "",
    ) -> FeedResult:
        if decision == "approved":
            relevant: bool | None = True
            failure = None
        elif decision == "rejected":
            if reason not in REJECT_REASONS:
                return FeedResult(False, "not added: a rejection needs one of the listed reasons")
            relevant = REJECT_REASONS[reason][1]
            failure = reason
        else:
            return FeedResult(False, f"not added: unknown decision {decision!r}")

        company = brief.company or ""
        profile_path = self.profiles_dir / f"{company}.json"
        if not company or not profile_path.exists():
            return FeedResult(False, f"not added: no profile file for {company or '(none)'}")
        profile = load_profile(profile_path)
        version = profile.get("version")
        if brief.profile_version is not None and brief.profile_version != version:
            return FeedResult(
                False,
                f"not added: the brief was made with {company} v{brief.profile_version}, "
                f"the profile file is v{version}",
            )

        source = brief.source or source_of(brief.document_id)
        sha256 = brief.sha256 or (
            self.resolve_sha256(source, brief.document_id) if self.resolve_sha256 else None
        )

        try:
            golden = GoldenSet.load(self.golden_path, profile_id=profile["id"])
        except ProfileMismatch as exc:
            return FeedResult(False, f"not added: {exc}")

        label_reason = note
        if failure:
            label_reason = f"{REJECT_REASONS[failure][0]}. {note}".strip().rstrip(".") + "."
        action = golden.record(
            doc_id=brief.document_id,
            title=brief.title,
            published=brief.published,
            source=source,
            language=brief.language or LANGUAGE.get(source, "und"),
            profile=company_view(profile),
            label=Label(
                doc_id=brief.document_id,
                relevant=relevant,
                reason=label_reason,
                must_cite=brief.document_id if relevant else None,
                labelled_by=by,
                sha256=sha256,
                profile_version=version,
                origin="approval-queue",
                failure=failure,
                extra={"brief_id": brief.id, "decision": decision},
            ),
            sha256=sha256,
        )
        kind = {True: "relevant", False: "not relevant", None: "unsure"}[relevant]
        missing = "" if sha256 else " (no sha256 known for this document)"
        return FeedResult(True, f"golden set: {action} as {kind}{missing}")


def raw_store_resolver(root: str | Path) -> Callable[[str, str], str | None] | None:
    """Look up the sha256 of a stored document, for briefs filed before they
    carried it. Only when the store holds exactly one version is the answer
    certain; with more, the agent may have read either, so it returns None."""
    path = Path(root)
    if not path.is_dir():
        return None

    from ..sources.base import RawStore

    store = RawStore(path)

    def resolve(source: str, document_id: str) -> str | None:
        versions = store.versions(source, document_id)
        return versions[0] if len(versions) == 1 else None

    return resolve
