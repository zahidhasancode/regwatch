"""S3 store tests, against an in-memory fake client.

A fake rather than moto: the surface used here is four calls, the fake is
twenty lines, and it keeps the test suite free of a heavy dependency. The
contract that matters — that this behaves identically to the local store — is
checked by running the same assertions against both.
"""

from __future__ import annotations

from datetime import date

import pytest

from regwatch.sources.base import DocumentRef, FetchedDocument, RawStore
from regwatch.sources.s3store import S3RawStore


class FakeS3:
    """Enough of the S3 API for the store, with botocore-shaped 404s."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.calls: list[str] = []

    def put_object(self, *, Bucket, Key, Body, ContentType=None):  # noqa: N803
        self.calls.append(f"put:{Key}")
        self.objects[Key] = Body if isinstance(Body, bytes) else str(Body).encode()
        return {}

    def get_object(self, *, Bucket, Key):  # noqa: N803
        self.calls.append(f"get:{Key}")
        if Key not in self.objects:
            raise self._missing()
        import io

        return {"Body": io.BytesIO(self.objects[Key])}

    def head_object(self, *, Bucket, Key):  # noqa: N803
        self.calls.append(f"head:{Key}")
        if Key not in self.objects:
            raise self._missing()
        return {"ContentLength": len(self.objects[Key])}

    def list_objects_v2(self, *, Bucket, Prefix="", ContinuationToken=None):  # noqa: N803
        keys = sorted(k for k in self.objects if k.startswith(Prefix))
        return {"Contents": [{"Key": k} for k in keys], "IsTruncated": False}

    @staticmethod
    def _missing() -> Exception:
        exc = Exception("Not Found")
        exc.response = {  # type: ignore[attr-defined]
            "Error": {"Code": "404"},
            "ResponseMetadata": {"HTTPStatusCode": 404},
        }
        return exc


def ref(doc_id="32026R2593", title="Title", published=date(2026, 11, 25)):
    return DocumentRef("eur-lex", doc_id, title, published, "eng", f"u/{doc_id}")


@pytest.fixture
def store() -> S3RawStore:
    return S3RawStore(bucket="b", client=FakeS3())


def test_put_get_round_trip(store):
    store.put(FetchedDocument(ref(), b"hello", "application/xhtml+xml"))
    assert store.get("eur-lex", "32026R2593") == b"hello"


def test_change_detection_matches_the_local_store(store):
    doc = FetchedDocument(ref(), b"v1", "application/xhtml+xml")
    _, changed = store.put(doc)
    assert changed is True

    _, changed = store.put(FetchedDocument(ref(), b"v1", "application/xhtml+xml"))
    assert changed is False

    _, changed = store.put(FetchedDocument(ref(), b"v2", "application/xhtml+xml"))
    assert changed is True
    assert store.get("eur-lex", "32026R2593") == b"v2"
    assert len(store.versions("eur-lex", "32026R2593")) == 2


def test_unchanged_document_is_not_re_uploaded(store):
    store.put(FetchedDocument(ref(), b"v1", "application/xhtml+xml"))
    store.client.calls.clear()
    store.put(FetchedDocument(ref(), b"v1", "application/xhtml+xml"))

    uploads = [c for c in store.client.calls if c.startswith("put:") and c.endswith(".bin")]
    assert uploads == [], "re-uploading identical bytes defeats the point of hashing"


def test_existence_check_uses_head_not_get(store):
    store.put(FetchedDocument(ref(), b"v1", "application/xhtml+xml"))
    store.client.calls.clear()
    store.has("eur-lex", "32026R2593", store.versions("eur-lex", "32026R2593")[0])

    assert any(c.startswith("head:") for c in store.client.calls)
    assert not any(c.startswith("get:") and c.endswith(".bin") for c in store.client.calls)


def test_metadata_records_the_previous_hash(store):
    store.put(FetchedDocument(ref(), b"v1", "application/xhtml+xml"))
    store.put(FetchedDocument(ref(), b"v2", "application/xhtml+xml"))

    meta = store.metadata("eur-lex", "32026R2593")
    assert meta["title"] == "Title"
    assert meta["published"] == "2026-11-25"
    assert meta["bytes"] == 2
    assert meta["previous_sha256"] is not None


def test_missing_document_is_none_not_an_error(store):
    assert store.current_hash("eur-lex", "nope") is None
    assert store.get("eur-lex", "nope") is None
    assert store.metadata("eur-lex", "nope") is None
    assert store.versions("eur-lex", "nope") == []


def test_iter_documents_is_newest_first(store):
    store.put(FetchedDocument(ref("A", published=date(2026, 1, 1)), b"a", "t"))
    store.put(FetchedDocument(ref("B", published=date(2026, 6, 1)), b"b", "t"))
    store.put(FetchedDocument(ref("C", published=date(2026, 3, 1)), b"c", "t"))

    assert [d["doc_id"] for d in store.iter_documents()] == ["B", "C", "A"]


def test_doc_ids_with_slashes_are_flattened(store):
    store.put(FetchedDocument(ref("BOE-A/2026/1"), b"x", "t"))
    assert store.get("eur-lex", "BOE-A/2026/1") == b"x"


def test_key_layout_matches_the_local_store(store, tmp_path):
    """Both stores must use the same layout, so `aws s3 sync` works and either
    can read what the other wrote."""
    doc = FetchedDocument(ref(), b"v1", "application/xhtml+xml")
    store.put(doc)
    local = RawStore(tmp_path)
    local.put(doc)

    digest = doc.sha256
    s3_keys = {k for k in store.client.objects}
    local_rel = {str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*") if p.is_file()}

    assert f"raw/eur-lex/32026R2593/{digest}.bin" in s3_keys
    assert f"eur-lex/32026R2593/{digest}.bin" in local_rel
    # same structure below the prefix
    assert {k[len("raw/") :] for k in s3_keys} == local_rel


@pytest.mark.parametrize("store_kind", ["local", "s3"])
def test_both_stores_behave_the_same(store_kind, tmp_path):
    s = RawStore(tmp_path) if store_kind == "local" else S3RawStore("b", client=FakeS3())

    _, changed = s.put(FetchedDocument(ref(), b"one", "t"))
    assert changed is True
    _, changed = s.put(FetchedDocument(ref(), b"one", "t"))
    assert changed is False
    assert s.get("eur-lex", "32026R2593") == b"one"
    assert s.metadata("eur-lex", "32026R2593")["bytes"] == 3
    assert len(list(s.iter_documents())) == 1


def test_etag_round_trips_through_s3(store):
    store.put(
        FetchedDocument(ref(), b"v1", "application/xhtml+xml", etag='"Con-123"')
    )
    assert store.current_etag("eur-lex", "32026R2593") == '"Con-123"'
    assert store.current_etag("eur-lex", "missing") is None


def test_metadata_is_refreshed_even_when_the_bytes_are_unchanged(store):
    """Same regression as the local store: without this, a stored document
    never gains an ETag and every crawl re-downloads it in full."""
    store.put(FetchedDocument(ref(), b"same", "application/xhtml+xml"))
    assert store.current_etag("eur-lex", "32026R2593") is None

    store.put(FetchedDocument(ref(), b"same", "application/xhtml+xml", etag='"Con-999"'))
    assert store.current_etag("eur-lex", "32026R2593") == '"Con-999"'
