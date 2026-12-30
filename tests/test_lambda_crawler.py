"""Handler tests. No AWS: the crawl function is stubbed, so these check the
message handling and the failure reporting, which is where the bugs live."""

from __future__ import annotations

import json
from datetime import date, timedelta

import pytest

from regwatch.lambdas import crawler
from regwatch.sources.base import DocumentRef, FetchedDocument
from regwatch.sources.s3store import S3RawStore
from test_s3store import FakeS3


def sqs_event(*bodies: str) -> dict:
    return {"Records": [{"messageId": f"m{i}", "body": body} for i, body in enumerate(bodies)]}


@pytest.fixture
def stub_crawl(monkeypatch):
    calls: list[dict] = []

    def fake(**kwargs):
        calls.append(kwargs)
        # keyed on language, not days: days is clamped to 90 so a sentinel
        # value there never reaches the crawl function
        if kwargs.get("language") == "boom":
            raise RuntimeError("provider down")
        return {"discovered": 1, "downloaded": 0, "not_modified": 1}

    monkeypatch.setattr(crawler, "crawl", fake)
    return calls


def test_a_single_message_runs_one_crawl(stub_crawl):
    out = crawler.handler(sqs_event(json.dumps({"task": "crawl", "days": 7})))
    assert out["batchItemFailures"] == []
    assert stub_crawl[0]["days"] == 7


def test_only_the_failing_message_is_reported(stub_crawl):
    """Without per-item reporting, one bad message sends the whole batch round
    again and the good ones are needlessly reprocessed."""
    out = crawler.handler(
        sqs_event(
            json.dumps({"days": 1}),
            json.dumps({"language": "boom"}),  # the stub raises on this
            json.dumps({"days": 2}),
        )
    )
    assert [f["itemIdentifier"] for f in out["batchItemFailures"]] == ["m1"]
    assert len(out["results"]) == 2, "the good messages still did their work"


@pytest.mark.parametrize("body", [json.dumps({"language": "boom"}), "this is not json"])
def test_a_batch_that_wholly_failed_is_a_lambda_error(stub_crawl, caplog, body):
    """The queue sends one message at a time, so this is every failed crawl.
    Returning it as a batch item failure left Lambda's Errors metric at 0, and
    the 2026-12-06 crawl failed three times without tripping the errors alarm."""
    with pytest.raises(crawler.BatchFailed, match="m0"):
        crawler.handler(sqs_event(body))
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "crawl_failed" in logged or "bad_message" in logged, "the cause is still logged"


def test_a_malformed_message_does_not_run_a_crawl(stub_crawl):
    out = crawler.handler(sqs_event("this is not json", json.dumps({"days": 1})))
    assert [f["itemIdentifier"] for f in out["batchItemFailures"]] == ["m0"]
    assert [c["days"] for c in stub_crawl] == [1]


def test_direct_invocation_without_sqs_records(stub_crawl):
    out = crawler.handler({"days": 5})
    assert out["discovered"] == 1
    assert stub_crawl[0]["days"] == 5


@pytest.mark.parametrize(
    ("given", "expected_days"),
    [({}, 10), ({"days": 0}, 1), ({"days": 10_000}, 90), ({"days": 30}, 30)],
)
def test_days_are_clamped(given, expected_days):
    """The message comes from a schedule someone may edit; a typo asking for
    10,000 days should not produce a very expensive crawl."""
    assert crawler._params(given)["days"] == expected_days


@pytest.mark.parametrize(
    ("given", "expected_limit"), [({}, 200), ({"limit": 0}, 1), ({"limit": 99_999}, 500)]
)
def test_limits_are_clamped(given, expected_limit):
    assert crawler._params(given)["limit"] == expected_limit


def test_missing_bucket_refuses_to_run(monkeypatch):
    """A crawl that silently stores nowhere looks like a success and is not."""
    monkeypatch.delenv("REGWATCH_BUCKET", raising=False)
    with pytest.raises(crawler.ConfigError, match="REGWATCH_BUCKET"):
        crawler._bucket()


def test_bucket_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("REGWATCH_BUCKET", "some-bucket")
    assert crawler._bucket() == "some-bucket"


def test_a_smoke_canary_is_acknowledged_without_a_crawl(stub_crawl, caplog):
    """The smoke test proves the queue-to-Lambda path; it must not start a crawl
    every time someone pushes to main."""
    caplog.set_level("INFO")
    canary = {"task": "smoke", "id": "smoke-run-1", "days": 1, "limit": 1}
    out = crawler.handler(sqs_event(json.dumps(canary)))
    assert out["batchItemFailures"] == []
    assert out["results"] == [{"task": "smoke", "id": "smoke-run-1"}]
    assert stub_crawl == []
    logged = [json.loads(r.getMessage()) for r in caplog.records]
    assert {"event": "smoke_canary", "id": "smoke-run-1", "messageId": "m0"} in logged


def test_the_summary_names_the_documents_it_handled(monkeypatch):
    """So the smoke test can look them up in the bucket instead of trusting counts."""
    refs = [
        DocumentRef("eur-lex", doc_id, "t", date(2026, 12, 1), "eng", f"u/{doc_id}")
        for doc_id in ("NEW", "SAME", "BROKEN")
    ]

    class FakeSource:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def discover(self, since, until):
            return iter(refs)

        def fetch(self, ref, etag=None, or_pdf=False):
            if ref.doc_id == "BROKEN":
                raise RuntimeError("500")
            if ref.doc_id == "SAME":
                return None  # 304 Not Modified
            return FetchedDocument(ref, b"<html/>", "application/xhtml+xml")

    class FakeStore:
        def __init__(self, **_):
            pass

        def metadata(self, source, doc_id):
            return None

        def put(self, doc):
            return "key", True

        def read_state(self, name):
            return None

        def write_state(self, name, value):
            pass

    monkeypatch.setattr(crawler, "EurLexSource", FakeSource)
    monkeypatch.setattr(crawler, "S3RawStore", FakeStore)
    summary = crawler.crawl(bucket="b", days=1, limit=3)
    assert summary["doc_ids"] == ["NEW", "SAME"]
    assert (summary["downloaded"], summary["not_modified"], summary["failed"]) == (1, 1, 1)


# ------------------------------------------- documents that would not download


class Crawls:
    """Runs the real crawl, day by day, over a fake EUR-Lex and an in-memory S3."""

    def __init__(self, monkeypatch):
        self.today = date(2026, 12, 21)
        self.listed: list[str] = []
        self.broken: set[str] = set()
        self.asked: list[tuple[str, bool]] = []
        self.s3 = FakeS3()
        outer = self

        class Source:
            def __init__(self, **_):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def discover(self, since, until):
                for doc_id in outer.listed:
                    yield DocumentRef("eur-lex", doc_id, "t", date(2026, 12, 18), "eng", "u")

            def fetch(self, ref, etag=None, or_pdf=False):
                outer.asked.append((ref.doc_id, or_pdf))
                if ref.doc_id in outer.broken:
                    raise RuntimeError("404")
                kind = (
                    "application/pdf" if ref.doc_id.startswith("PDF") else "application/xhtml+xml"
                )
                return FetchedDocument(ref, b"<html/>", kind)

        class Today(date):
            @classmethod
            def today(cls):
                return outer.today

        monkeypatch.setattr(crawler, "EurLexSource", Source)
        monkeypatch.setattr(crawler, "date", Today)
        monkeypatch.setattr(
            crawler, "S3RawStore", lambda bucket: S3RawStore(bucket=bucket, client=self.s3)
        )

    def run(self, *, after: int = 0, **kwargs) -> dict:
        self.today += timedelta(days=after)
        self.asked.clear()
        return crawler.crawl(bucket="b", **kwargs)


@pytest.fixture
def crawls(monkeypatch) -> Crawls:
    return Crawls(monkeypatch)


def test_a_document_that_failed_is_tried_after_it_has_left_the_window(crawls):
    """Five documents dated 18 December 2026 failed every day until the window
    passed them, and nothing would ever have asked for them again."""
    crawls.listed, crawls.broken = ["OK", "BROKEN"], {"BROKEN"}
    assert crawls.run()["failed"] == 1

    crawls.listed = ["OK"]
    crawls.broken = set()
    out = crawls.run(after=20)
    assert out["retried"] == 1
    assert "BROKEN" in out["doc_ids"]

    assert crawls.run(after=1)["retried"] == 0, "once fetched, it is no longer waiting"


def test_a_document_still_in_the_window_is_not_asked_for_twice(crawls):
    crawls.listed, crawls.broken = ["OK", "BROKEN"], {"BROKEN"}
    crawls.run()
    crawls.run(after=1)
    assert [doc_id for doc_id, _ in crawls.asked] == ["OK", "BROKEN"]


def test_a_document_that_keeps_failing_is_reported(crawls, caplog):
    def overdue() -> list[dict]:
        logged = [r.getMessage() for r in caplog.records if "fetch_overdue" in r.getMessage()]
        caplog.clear()
        return [json.loads(m) for m in logged]

    crawls.listed, crawls.broken = ["OK", "BROKEN"], {"BROKEN"}
    crawls.run()
    assert overdue() == []
    assert crawls.run(after=9)["overdue"] == []
    assert overdue() == [], "it may still arrive, and the window still covers it"

    crawls.listed = ["OK"]
    assert crawls.run(after=1)["overdue"] == ["BROKEN"]
    assert overdue() == [{"event": "fetch_overdue", "doc_ids": ["BROKEN"]}]


def test_the_limit_takes_new_documents_before_waiting_ones(crawls):
    """The smoke test crawls with limit 1 and needs a document that downloads."""
    crawls.listed, crawls.broken = ["BROKEN"], {"BROKEN"}
    crawls.run()
    crawls.listed = ["OK"]
    assert crawls.run(after=20, limit=1)["doc_ids"] == ["OK"]
    crawls.broken = set()
    assert "BROKEN" in crawls.run(after=1)["doc_ids"], "and the waiting one is not forgotten"


def test_an_empty_answer_for_a_whole_window_is_a_failed_crawl(crawls):
    """In the year to 28 December 2026 the emptiest 10-day window had 13
    documents, and the endpoint sometimes answers a normal 200 with none."""
    with pytest.raises(crawler.NothingDiscovered, match="2026-12-11..2026-12-21"):
        crawls.run(days=10)
    assert crawls.run(days=2)["discovered"] == 0, "a weekend can be empty"


def test_the_pdf_never_replaces_a_text_version_already_held(crawls):
    crawls.listed = ["DOC", "PDF-ONLY"]
    crawls.run()
    crawls.run(after=1)
    assert crawls.asked == [("DOC", False), ("PDF-ONLY", True)]
