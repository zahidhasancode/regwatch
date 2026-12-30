"""The raw store, backed by S3.

Deliberately the same key layout as the local store:

    raw/<source>/<doc_id>/<sha256>.bin
    raw/<source>/<doc_id>/<sha256>.json
    raw/<source>/<doc_id>/latest

so a local directory can be synced to the bucket with `aws s3 sync` and either
store can read it. The local one stays the default for development and tests;
this one is what runs in Lambda.

`has()` is a HEAD, not a GET: change detection must not pay to download a
document it already holds, since skipping the download is the entire point.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from typing import Any

from .base import FetchedDocument


@dataclass
class S3RawStore:
    bucket: str
    prefix: str = "raw"
    client: Any = None
    _client: Any = field(default=None, repr=False, init=False)

    def __post_init__(self) -> None:
        self._client = self.client
        if self._client is None:
            try:
                import boto3
            except ImportError as exc:  # pragma: no cover - depends on extras
                raise RuntimeError("boto3 is required for S3RawStore") from exc
            self._client = boto3.client("s3")

    # ------------------------------------------------------------------ keys

    def _dir(self, source: str, doc_id: str) -> str:
        return f"{self.prefix}/{source}/{doc_id.replace('/', '_')}"

    def _blob_key(self, source: str, doc_id: str, digest: str) -> str:
        return f"{self._dir(source, doc_id)}/{digest}.bin"

    def _meta_key(self, source: str, doc_id: str, digest: str) -> str:
        return f"{self._dir(source, doc_id)}/{digest}.json"

    def _pointer_key(self, source: str, doc_id: str) -> str:
        return f"{self._dir(source, doc_id)}/latest"

    # --------------------------------------------------------------- helpers

    def _get_bytes(self, key: str) -> bytes | None:
        try:
            return self._client.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except Exception as exc:  # noqa: BLE001 - botocore raises a dynamic class
            if _is_missing(exc):
                return None
            raise

    def _exists(self, key: str) -> bool:
        try:
            self._client.head_object(Bucket=self.bucket, Key=key)
            return True
        except Exception as exc:  # noqa: BLE001
            if _is_missing(exc):
                return False
            raise

    # ------------------------------------------------------------------- api

    def current_hash(self, source: str, doc_id: str) -> str | None:
        raw = self._get_bytes(self._pointer_key(source, doc_id))
        if raw is None:
            return None
        return raw.decode("utf-8").strip() or None

    def has(self, source: str, doc_id: str, sha256: str) -> bool:
        return self._exists(self._blob_key(source, doc_id, sha256))

    def current_etag(self, source: str, doc_id: str) -> str | None:
        """The ETag of the stored version, for a conditional re-fetch."""
        meta = self.metadata(source, doc_id)
        return (meta or {}).get("etag")

    def put(self, doc: FetchedDocument) -> tuple[str, bool]:
        """Store the document. Returns (key, changed)."""
        digest = doc.sha256
        source, doc_id = doc.ref.source, doc.ref.doc_id
        blob_key = self._blob_key(source, doc_id, digest)
        previous = self.current_hash(source, doc_id)
        changed = previous != digest

        if not self._exists(blob_key):
            self._client.put_object(
                Bucket=self.bucket,
                Key=blob_key,
                Body=doc.content,
                ContentType=doc.content_type,
            )

        # Always refresh metadata: fetched_at and the ETag change even when the
        # bytes do not, and without this a stored document never gains an ETag.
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
        self._client.put_object(
            Bucket=self.bucket,
            Key=self._meta_key(source, doc_id, digest),
            Body=json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8"),
            ContentType="application/json",
        )

        self._client.put_object(
            Bucket=self.bucket,
            Key=self._pointer_key(source, doc_id),
            Body=digest.encode("utf-8"),
            ContentType="text/plain",
        )
        return blob_key, changed

    def get(self, source: str, doc_id: str, sha256: str | None = None) -> bytes | None:
        digest = sha256 or self.current_hash(source, doc_id)
        if not digest:
            return None
        return self._get_bytes(self._blob_key(source, doc_id, digest))

    def metadata(
        self, source: str, doc_id: str, sha256: str | None = None
    ) -> dict[str, Any] | None:
        digest = sha256 or self.current_hash(source, doc_id)
        if not digest:
            return None
        raw = self._get_bytes(self._meta_key(source, doc_id, digest))
        return json.loads(raw.decode("utf-8")) if raw else None

    def versions(self, source: str, doc_id: str) -> list[str]:
        keys = self._list(f"{self._dir(source, doc_id)}/")
        return sorted(k.rsplit("/", 1)[-1][:-4] for k in keys if k.endswith(".bin"))

    def iter_documents(self, source: str | None = None) -> Iterator[dict[str, Any]]:
        """Metadata for every document in the bucket, newest publication first."""
        prefix = f"{self.prefix}/{source}/" if source else f"{self.prefix}/"
        found: list[dict[str, Any]] = []
        for key in self._list(prefix):
            if not key.endswith("/latest"):
                continue
            digest = (self._get_bytes(key) or b"").decode("utf-8").strip()
            if not digest:
                continue
            meta_raw = self._get_bytes(f"{key[: -len('latest')]}{digest}.json")
            if meta_raw is None:
                continue
            try:
                found.append(json.loads(meta_raw.decode("utf-8")))
            except json.JSONDecodeError:
                continue
        found.sort(key=lambda m: str(m.get("published", "")), reverse=True)
        yield from found

    # ----------------------------------------------------------------- state

    def read_state(self, name: str) -> Any:
        """A small JSON note a crawl leaves for the next one, or None. Kept
        outside `raw/`, so nothing takes it for a document."""
        raw = self._get_bytes(f"state/{name}.json")
        return json.loads(raw) if raw else None

    def write_state(self, name: str, value: Any) -> None:
        self._client.put_object(
            Bucket=self.bucket,
            Key=f"state/{name}.json",
            Body=json.dumps(value, indent=2, ensure_ascii=False).encode("utf-8"),
            ContentType="application/json",
        )

    def _list(self, prefix: str) -> list[str]:
        keys: list[str] = []
        token: str | None = None
        while True:
            kwargs: dict[str, Any] = {"Bucket": self.bucket, "Prefix": prefix}
            if token:
                kwargs["ContinuationToken"] = token
            page = self._client.list_objects_v2(**kwargs)
            keys.extend(obj["Key"] for obj in page.get("Contents", []))
            if not page.get("IsTruncated"):
                break
            token = page.get("NextContinuationToken")
            if not token:
                break
        return keys


def _is_missing(exc: Exception) -> bool:
    """True for 404/NoSuchKey, whichever shape botocore raises it in."""
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        code = str(response.get("Error", {}).get("Code", ""))
        status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if code in {"404", "NoSuchKey", "NotFound"} or status == 404:
            return True
    return type(exc).__name__ in {"NoSuchKey", "ClientError404"}
