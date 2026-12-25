"""Handler tests. No AWS: the crawl function is stubbed, so these check the
message handling and the failure reporting, which is where the bugs live."""

from __future__ import annotations

import json

import pytest

from regwatch.lambdas import crawler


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
    from datetime import date

    from regwatch.sources.base import DocumentRef, FetchedDocument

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

        def fetch(self, ref, etag=None):
            if ref.doc_id == "BROKEN":
                raise RuntimeError("500")
            if ref.doc_id == "SAME":
                return None  # 304 Not Modified
            return FetchedDocument(ref, b"<html/>", "application/xhtml+xml")

    class FakeStore:
        def __init__(self, **_):
            pass

        def current_etag(self, source, doc_id):
            return None

        def put(self, doc):
            return "key", True

    monkeypatch.setattr(crawler, "EurLexSource", FakeSource)
    monkeypatch.setattr(crawler, "S3RawStore", FakeStore)
    summary = crawler.crawl(bucket="b", days=1, limit=3)
    assert summary["doc_ids"] == ["NEW", "SAME"]
    assert (summary["downloaded"], summary["not_modified"], summary["failed"]) == (1, 1, 1)
