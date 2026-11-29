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


def test_malformed_json_is_reported_not_retried_forever(stub_crawl):
    out = crawler.handler(sqs_event("this is not json"))
    assert [f["itemIdentifier"] for f in out["batchItemFailures"]] == ["m0"]
    assert stub_crawl == [], "a message that cannot parse should not run a crawl"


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
