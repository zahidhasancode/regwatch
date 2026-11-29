"""What every source has to provide, and the raw store they all write to.

A source does two things: *discover* which documents exist in a window, and
*fetch* one document's bytes. Those are separate because discovery is cheap and
repeatable while fetching is slow and rate-limited, and because keeping them
apart lets a crawl resume without re-fetching anything.

Raw bytes are stored content-addressed. That gives change detection for free:
if the hash matches what is already stored, the document has not changed and
nothing downstream needs to run again.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Protocol


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class DocumentRef:
    """A document a source knows about, before its content is fetched."""

    source: str
    doc_id: str  # CELEX for EUR-Lex, BOE id for the BOE
    title: str
    published: date
    language: str  # ISO 639-3, as EUR-Lex uses ("eng", "spa")
    url: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class FetchedDocument:
    ref: DocumentRef
    content: bytes
    content_type: str
    fetched_at: datetime = field(default_factory=_now)
    # Validators from the server, kept so the next crawl can ask "has this
    # changed?" instead of downloading it again to find out.
    etag: str | None = None
    last_modified: str | None = None

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.content).hexdigest()


class Source(Protocol):
    name: str

    def discover(self, since: date, until: date) -> Iterator[DocumentRef]: ...
    def fetch(self, ref: DocumentRef) -> FetchedDocument: ...


class RawStore:
    """Content-addressed storage for fetched bytes.

    Layout, chosen so it maps onto S3 keys unchanged when this moves to AWS:

        raw/<source>/<doc_id>/<sha256>.bin      the bytes, exactly as served
        raw/<source>/<doc_id>/<sha256>.json     the reference and fetch metadata
        raw/<source>/<doc_id>/latest            the current sha256

    Fetch once, keep forever. Re-running a later stage over last month's
    documents then costs nothing and hits no rate limit.
    """

    def __init__(self, root: str | Path = "raw"):
        self.root = Path(root)

    def _dir(self, source: str, doc_id: str) -> Path:
        safe = doc_id.replace("/", "_")
        return self.root / source / safe

    def current_hash(self, source: str, doc_id: str) -> str | None:
        pointer = self._dir(source, doc_id) / "latest"
        if not pointer.exists():
            return None
        return pointer.read_text(encoding="utf-8").strip() or None

    def has(self, source: str, doc_id: str, sha256: str) -> bool:
        return (self._dir(source, doc_id) / f"{sha256}.bin").exists()

    def current_etag(self, source: str, doc_id: str) -> str | None:
        """The ETag of the stored version, for a conditional re-fetch."""
        meta = self.metadata(source, doc_id)
        return (meta or {}).get("etag")

    def put(self, doc: FetchedDocument) -> tuple[Path, bool]:
        """Store the document. Returns (path, changed).

        `changed` is False when these exact bytes were already stored, which is
        the signal that nothing downstream needs to run.
        """
        d = self._dir(doc.ref.source, doc.ref.doc_id)
        d.mkdir(parents=True, exist_ok=True)
        digest = doc.sha256
        blob = d / f"{digest}.bin"
        previous = self.current_hash(doc.ref.source, doc.ref.doc_id)
        changed = previous != digest

        if not blob.exists():
            blob.write_bytes(doc.content)

        # Metadata is rewritten on every fetch even when the bytes are
        # unchanged, because fetched_at and the ETag move on. Writing it only
        # for new blobs meant a document already in the store never acquired an
        # ETag, so the conditional re-fetch could never fire.
        meta = {
            **asdict(doc.ref),
            "published": doc.ref.published.isoformat(),
            "sha256": digest,
            "content_type": doc.content_type,
            "bytes": len(doc.content),
            "fetched_at": doc.fetched_at.isoformat(),
            "previous_sha256": previous,
            "etag": doc.etag,
            "last_modified": doc.last_modified,
        }
        (d / f"{digest}.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        (d / "latest").write_text(digest, encoding="utf-8")
        return blob, changed

    def get(self, source: str, doc_id: str, sha256: str | None = None) -> bytes | None:
        digest = sha256 or self.current_hash(source, doc_id)
        if not digest:
            return None
        blob = self._dir(source, doc_id) / f"{digest}.bin"
        return blob.read_bytes() if blob.exists() else None

    def metadata(
        self, source: str, doc_id: str, sha256: str | None = None
    ) -> dict[str, Any] | None:
        digest = sha256 or self.current_hash(source, doc_id)
        if not digest:
            return None
        path = self._dir(source, doc_id) / f"{digest}.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def versions(self, source: str, doc_id: str) -> list[str]:
        """Every hash stored for this document, oldest file first.

        An amended regulation produces a second version; the diff between them
        is what the agent is actually asked to assess.
        """
        d = self._dir(source, doc_id)
        if not d.exists():
            return []
        blobs = sorted(d.glob("*.bin"), key=lambda p: p.stat().st_mtime)
        return [p.stem for p in blobs]

    def iter_documents(self, source: str | None = None) -> Iterator[dict[str, Any]]:
        """Metadata for every document currently stored, newest publication first.

        This is what the labelling tool walks: everything already fetched, so
        labelling needs no network and can be done offline.
        """
        roots = [self.root / source] if source else sorted(self.root.glob("*"))
        found: list[dict[str, Any]] = []
        for root in roots:
            if not root.is_dir():
                continue
            for doc_dir in sorted(root.iterdir()):
                if not doc_dir.is_dir():
                    continue
                pointer = doc_dir / "latest"
                if not pointer.exists():
                    continue
                digest = pointer.read_text(encoding="utf-8").strip()
                meta_path = doc_dir / f"{digest}.json"
                if not meta_path.exists():
                    continue
                try:
                    found.append(json.loads(meta_path.read_text(encoding="utf-8")))
                except json.JSONDecodeError:
                    continue
        found.sort(key=lambda m: str(m.get("published", "")), reverse=True)
        yield from found


class RateLimiter:
    """Minimum interval between calls. Public services are a shared resource and
    a crawler that hammers them gets blocked, which is a self-inflicted outage."""

    def __init__(self, min_interval_s: float = 1.0):
        self.min_interval_s = min_interval_s
        self._last = 0.0

    def wait(self) -> None:
        if self.min_interval_s <= 0:
            return
        elapsed = time.monotonic() - self._last
        if elapsed < self.min_interval_s:
            time.sleep(self.min_interval_s - elapsed)
        self._last = time.monotonic()


def backoff_delays(
    attempts: int, *, base: float = 1.0, cap: float = 30.0, jitter: bool = True
) -> list[float]:
    """Exponential backoff with full jitter.

    Jitter matters: without it every worker retries on the same beat and the
    retry storm keeps the service down.
    """
    out = []
    for i in range(attempts):
        delay = min(cap, base * (2**i))
        out.append(random.uniform(0, delay) if jitter else delay)
    return out
