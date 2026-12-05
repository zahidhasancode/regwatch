"""Smoke-check tests, against in-memory fakes of the AWS clients.

No AWS and no network: these check the verdicts — that a broken stack fails
loudly, and that the checks clean up after themselves — not AWS itself. Running
`make smoke` against the deployed stack is what checks AWS.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from regwatch import smoke
from regwatch.agent.llm import ScriptedLLM
from regwatch.smoke import AgentSmoke, CheckFailed, Clients, Stack

PROFILE = Path(__file__).resolve().parents[1] / "evals" / "profiles" / "lexflow-ai.json"
REAL_MODEL = "claude-haiku-4-5-20251001"
TRIAGED_OUT = json.dumps({"maybe_relevant": False, "why": "not for this company"})

ACCOUNT = "123456789012"
STACK = Stack(account=ACCOUNT, region="eu-south-2")


def _missing() -> Exception:
    exc = Exception("Not Found")
    exc.response = {"Error": {"Code": "404"}, "ResponseMetadata": {"HTTPStatusCode": 404}}  # type: ignore[attr-defined]
    return exc


class FakeS3:
    def __init__(self, *, corrupt: bool = False) -> None:
        self.objects: dict[str, bytes] = {}
        self.deleted: list[tuple[str, str | None]] = []
        self.corrupt = corrupt

    def put_object(self, *, Bucket, Key, Body, ContentType=None):  # noqa: N803
        self.objects[Key] = Body
        return {"VersionId": "v1"}

    def get_object(self, *, Bucket, Key, VersionId=None):  # noqa: N803
        if Key not in self.objects:
            raise _missing()
        body = b"garbled" if self.corrupt and Key.startswith("smoke/") else self.objects[Key]
        return {"Body": io.BytesIO(body)}

    def head_object(self, *, Bucket, Key):  # noqa: N803
        if Key not in self.objects:
            raise _missing()
        return {}

    def delete_object(self, *, Bucket, Key, VersionId=None):  # noqa: N803
        self.deleted.append((Key, VersionId))
        self.objects.pop(Key, None)
        return {}


class FakeSQS:
    def __init__(self, dlq_counts: dict[str, str] | None = None) -> None:
        self.sent: list[tuple[str, dict]] = []
        self.dlq_counts = dlq_counts or {}

    def get_queue_url(self, *, QueueName):  # noqa: N803
        return {"QueueUrl": f"https://sqs.example/{QueueName}"}

    def send_message(self, *, QueueUrl, MessageBody):  # noqa: N803
        self.sent.append((QueueUrl, json.loads(MessageBody)))
        return {"MessageId": "m1"}

    def get_queue_attributes(self, *, QueueUrl, AttributeNames):  # noqa: N803
        return {"Attributes": {k: self.dlq_counts.get(k, "0") for k in AttributeNames}}

    def receive_message(self, **_):
        raise AssertionError("the smoke test must never receive from a queue the crawler consumes")


class FakeLogs:
    """Returns `pages` in order on each search; a page is (messages, next_token)."""

    def __init__(self, searches: list[list[tuple[list[str], str | None]]]) -> None:
        self.searches = searches
        self.calls: list[dict] = []
        self._search = -1
        self._page = 0

    def filter_log_events(self, **kwargs):
        self.calls.append(kwargs)
        if "nextToken" not in kwargs:
            self._search = min(self._search + 1, len(self.searches) - 1)
            self._page = 0
        messages, token = self.searches[self._search][self._page]
        self._page += 1
        out = {"events": [{"message": m} for m in messages]}
        if token:
            out["nextToken"] = token
        return out


class FakeScheduler:
    def __init__(self, state: str = "ENABLED") -> None:
        self.state = state

    def get_schedule(self, *, Name, GroupName):  # noqa: N803
        return {
            "Name": Name,
            "State": self.state,
            "ScheduleExpression": "cron(30 6 * * ? *)",
            "ScheduleExpressionTimezone": "Europe/Madrid",
        }


class FakeCloudWatch:
    def __init__(self, states: dict[str, str]) -> None:
        self.states = states

    def describe_alarms(self, *, AlarmNames, AlarmTypes):  # noqa: N803
        return {
            "MetricAlarms": [
                {"AlarmName": n, "StateValue": self.states[n]}
                for n in AlarmNames
                if n in self.states
            ]
        }


class FakeLambda:
    def __init__(self, payload, *, function_error: str | None = None) -> None:
        self.payload = payload
        self.function_error = function_error
        self.invocations: list[dict] = []

    def invoke(self, *, FunctionName, InvocationType, Payload):  # noqa: N803
        self.invocations.append(
            {"name": FunctionName, "type": InvocationType, "event": json.loads(Payload)}
        )
        out = {"StatusCode": 200, "Payload": io.BytesIO(json.dumps(self.payload).encode())}
        if self.function_error:
            out["FunctionError"] = self.function_error
        return out


def crawl_summary(**overrides):
    summary = {
        "since": "2026-11-25",
        "until": "2026-12-05",
        "discovered": 1,
        "downloaded": 0,
        "not_modified": 1,
        "failed": 0,
        "doc_ids": ["32026R2593"],
    }
    return {**summary, **overrides}


def stored(s3: FakeS3, doc_id: str = "32026R2593", digest: str = "abc") -> FakeS3:
    s3.objects[f"raw/eur-lex/{doc_id}/latest"] = digest.encode()
    s3.objects[f"raw/eur-lex/{doc_id}/{digest}.bin"] = b"<html><p>Article 1</p></html>"
    meta = {
        "source": "eur-lex",
        "doc_id": doc_id,
        "sha256": digest,
        "title": "A regulation on something",
        "published": "2026-12-01",
    }
    s3.objects[f"raw/eur-lex/{doc_id}/{digest}.json"] = json.dumps(meta).encode()
    return s3


class FakeSSM:
    def __init__(self, value: str) -> None:
        self.value = value
        self.asked: list[tuple[str, bool]] = []

    def get_parameter(self, *, Name, WithDecryption):  # noqa: N803
        self.asked.append((Name, WithDecryption))
        return {"Parameter": {"Value": self.value}}


def agent_opts(tmp_path, *, llm=None, cap=0.05, doc_id=None) -> AgentSmoke:
    if llm is None:
        llm = ScriptedLLM(replies=[TRIAGED_OUT], model=REAL_MODEL)
    return AgentSmoke(
        cap_usd=cap,
        model="claude-haiku-4-5",
        profile=PROFILE,
        trace=tmp_path / "smoke.runs.jsonl",
        doc_id=doc_id,
        llm=llm,
    )


def clients(**overrides) -> Clients:
    ok_alarms = {n: "OK" for n in STACK.alarms}
    canary_seen = [[(['{"event": "smoke_canary", "id": "run-1"}'], None)]]
    defaults = dict(
        s3=stored(FakeS3()),
        sqs=FakeSQS(),
        logs=FakeLogs(canary_seen),
        scheduler=FakeScheduler(),
        cloudwatch=FakeCloudWatch(ok_alarms),
        lambda_=FakeLambda(crawl_summary()),
    )
    return Clients(**{**defaults, **overrides})


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


# ----------------------------------------------------------------------- s3


def test_s3_round_trip_deletes_the_exact_version():
    """A plain delete on a versioned bucket leaves the canary behind a marker."""
    s3 = FakeS3()
    detail = smoke.check_s3(STACK, clients(s3=s3), "run-1")
    assert s3.deleted == [("smoke/run-1.txt", "v1")]
    assert "smoke/run-1.txt" not in s3.objects
    assert "version deleted" in detail


def test_s3_mismatch_fails_and_still_cleans_up():
    s3 = FakeS3(corrupt=True)
    with pytest.raises(CheckFailed, match="differ"):
        smoke.check_s3(STACK, clients(s3=s3), "run-1")
    assert s3.deleted == [("smoke/run-1.txt", "v1")]


# ---------------------------------------------------------------------- sqs


def test_canary_goes_through_the_work_queue_and_is_acknowledged():
    sqs = FakeSQS()
    clock = FakeClock()
    logs = FakeLogs([[([], None)], [(['{"event": "smoke_canary", "id": "run-1"}'], None)]])
    detail = smoke.check_sqs(
        STACK, clients(sqs=sqs, logs=logs), "run-1", timeout_s=60, clock=clock, sleep=clock.sleep
    )
    url, body = sqs.sent[0]
    assert url.endswith("regwatch-dev-work")
    assert body["task"] == "smoke" and body["id"] == "run-1"
    assert logs.calls[0]["logGroupName"] == "/aws/lambda/regwatch-dev-crawler"
    assert logs.calls[0]["filterPattern"] == '"run-1"'
    assert "acknowledged" in detail


def test_canary_asks_for_the_smallest_crawl_in_case_the_handler_is_old():
    """A crawler that predates the canary treats it as a crawl request. It must
    then crawl one document over one day, not the default 200 over ten."""
    sqs = FakeSQS()
    smoke.check_sqs(STACK, clients(sqs=sqs), "run-1", timeout_s=60)
    _, body = sqs.sent[0]
    assert (body["days"], body["limit"]) == (1, 1)


def test_canary_search_follows_pagination():
    logs = FakeLogs([[([], "page-2"), (['{"event": "smoke_canary"}'], None)]])
    smoke.check_sqs(STACK, clients(logs=logs), "run-1", timeout_s=60)
    assert logs.calls[1]["nextToken"] == "page-2"


def test_unacknowledged_canary_fails_after_the_timeout():
    clock = FakeClock()
    logs = FakeLogs([[([], None)]])
    with pytest.raises(CheckFailed, match="did not acknowledge"):
        smoke.check_sqs(
            STACK, clients(logs=logs), "run-1", timeout_s=30, clock=clock, sleep=clock.sleep
        )
    assert clock.now - 1_000_000.0 >= 30


def test_a_log_line_that_is_not_the_acknowledgement_does_not_count():
    clock = FakeClock()
    logs = FakeLogs([[(['{"event": "crawl_complete", "note": "run-1"}'], None)]])
    with pytest.raises(CheckFailed):
        smoke.check_sqs(
            STACK, clients(logs=logs), "run-1", timeout_s=10, clock=clock, sleep=clock.sleep
        )


# ---------------------------------------------------------------------- dlq


def test_empty_dlq_passes():
    assert "empty" in smoke.check_dlq(STACK, clients())


def test_any_message_in_the_dlq_fails():
    sqs = FakeSQS({"ApproximateNumberOfMessagesNotVisible": "2"})
    with pytest.raises(CheckFailed, match="2 message"):
        smoke.check_dlq(STACK, clients(sqs=sqs))


# ---------------------------------------------------------------- schedule


def test_enabled_schedule_passes():
    assert "ENABLED" in smoke.check_schedule(STACK, clients())


def test_disabled_schedule_fails():
    with pytest.raises(CheckFailed, match="DISABLED"):
        smoke.check_schedule(STACK, clients(scheduler=FakeScheduler("DISABLED")))


# ------------------------------------------------------------------ alarms


def test_alarms_ok_or_insufficient_data_pass():
    states = {n: "OK" for n in STACK.alarms}
    states["regwatch-dev-queue-age"] = "INSUFFICIENT_DATA"
    smoke.check_alarms(STACK, clients(cloudwatch=FakeCloudWatch(states)))


def test_an_alarm_in_alarm_fails():
    states = {n: "OK" for n in STACK.alarms}
    states["regwatch-dev-dlq-not-empty"] = "ALARM"
    with pytest.raises(CheckFailed, match="in ALARM: regwatch-dev-dlq-not-empty"):
        smoke.check_alarms(STACK, clients(cloudwatch=FakeCloudWatch(states)))


def test_a_missing_alarm_fails():
    states = {n: "OK" for n in STACK.alarms if not n.endswith("crawler-errors")}
    with pytest.raises(CheckFailed, match="missing: regwatch-dev-crawler-errors"):
        smoke.check_alarms(STACK, clients(cloudwatch=FakeCloudWatch(states)))


# ----------------------------------------------------------------- crawler


def test_crawler_is_invoked_on_one_document_and_the_document_is_in_the_bucket():
    lam = FakeLambda(crawl_summary())
    detail = smoke.check_crawler(STACK, clients(lambda_=lam), days=10)
    assert lam.invocations == [
        {
            "name": "regwatch-dev-crawler",
            "type": "RequestResponse",
            "event": {"days": 10, "limit": 1},
        }
    ]
    assert "32026R2593 unchanged" in detail


def test_a_document_reported_but_missing_from_the_bucket_fails():
    """The counts the function returns are not taken on trust."""
    with pytest.raises(CheckFailed, match="not in"):
        smoke.check_crawler(STACK, clients(s3=FakeS3()), days=10)


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        (crawl_summary(failed=1, not_modified=0, doc_ids=[]), "failed"),
        (crawl_summary(discovered=0, not_modified=0, doc_ids=[]), "no documents"),
        (crawl_summary(downloaded=0, not_modified=0, doc_ids=[]), "expected one document"),
        ({k: v for k, v in crawl_summary().items() if k != "doc_ids"}, "predates"),
        (None, "not a crawl summary"),
    ],
)
def test_a_bad_crawl_summary_fails(payload, match):
    with pytest.raises(CheckFailed, match=match):
        smoke.check_crawler(STACK, clients(lambda_=FakeLambda(payload)), days=10)


def test_a_function_error_fails_with_its_message():
    lam = FakeLambda({"errorMessage": "REGWATCH_BUCKET is not set"}, function_error="Unhandled")
    with pytest.raises(CheckFailed, match="REGWATCH_BUCKET is not set"):
        smoke.check_crawler(STACK, clients(lambda_=lam), days=10)


# ------------------------------------------------------------------ runner


def test_every_check_runs_and_passes_on_a_healthy_stack(tmp_path):
    results = smoke.run(
        STACK, clients(), run_id="run-1", sleep=lambda s: None, agent=agent_opts(tmp_path)
    )
    assert [r.name for r in results] == list(smoke.CHECKS)
    assert all(r.ok for r in results), [r.line() for r in results]


def test_the_agent_runs_on_the_document_the_crawler_confirmed(tmp_path):
    results = smoke.run(
        STACK,
        clients(),
        run_id="run-1",
        only=["crawler", "agent"],
        agent=agent_opts(tmp_path),
    )
    assert results[1].ok, results[1].detail
    assert results[1].detail.startswith("32026R2593 ")


def test_one_failure_does_not_stop_the_others(tmp_path):
    class Broken:
        def get_schedule(self, **_):
            raise RuntimeError("AccessDenied")

    results = smoke.run(
        STACK,
        clients(scheduler=Broken()),
        run_id="run-1",
        sleep=lambda s: None,
        agent=agent_opts(tmp_path),
    )
    by_name = {r.name: r for r in results}
    assert not by_name["schedule"].ok
    assert by_name["schedule"].detail == "RuntimeError: AccessDenied"
    assert sum(r.ok for r in results) == len(smoke.CHECKS) - 1


def test_the_account_id_never_reaches_the_output():
    """Workflow logs on a public repository are public."""
    results = smoke.run(STACK, clients(), run_id="run-1", only=["s3"])
    assert ACCOUNT not in results[0].detail
    assert "regwatch-dev-raw-<account>" in results[0].detail


def test_an_unknown_check_name_is_refused():
    with pytest.raises(ValueError, match="unknown check"):
        smoke.run(STACK, clients(), run_id="run-1", only=["s3", "nope"])


# ------------------------------------------------------------------- agent


def test_agent_run_records_a_real_model_id_cost_and_latency(tmp_path):
    opts = agent_opts(tmp_path)
    detail = smoke.check_agent(STACK, clients(), opts, doc_id="32026R2593")
    assert f"triaged_out on {REAL_MODEL}: 1 call(s)" in detail
    assert "(cap $0.05)" in detail
    written = [json.loads(line) for line in opts.trace.read_text().splitlines()]
    assert written[-1]["steps"][0]["model"] == REAL_MODEL


def test_a_mock_model_fails(tmp_path):
    opts = agent_opts(tmp_path, llm=ScriptedLLM(replies=[TRIAGED_OUT], model="mock"))
    with pytest.raises(CheckFailed, match="not a real Claude model id"):
        smoke.check_agent(STACK, clients(), opts, doc_id="32026R2593")


def test_hitting_the_cost_cap_fails_loudly(tmp_path):
    """A relevant document asks for more calls; the cap stops the second one."""
    pricey = ScriptedLLM(
        replies=[json.dumps({"maybe_relevant": True, "why": "maybe"})],
        model=REAL_MODEL,
        tokens_in=60_000,  # $0.06 at Haiku 4.5's $1 per million input tokens
        tokens_out=10,
    )
    opts = agent_opts(tmp_path, llm=pricey)
    with pytest.raises(CheckFailed, match="hit its cap"):
        smoke.check_agent(STACK, clients(), opts, doc_id="32026R2593")
    assert len(pricey.prompts) == 1, "no call is made once the cap is reached"


def test_one_call_that_overshoots_the_cap_still_fails(tmp_path):
    pricey = ScriptedLLM(replies=[TRIAGED_OUT], model=REAL_MODEL, tokens_in=60_000, tokens_out=10)
    with pytest.raises(CheckFailed, match="over the \\$0.05 cap"):
        smoke.check_agent(STACK, clients(), agent_opts(tmp_path, llm=pricey), doc_id="32026R2593")


def test_no_document_to_run_on_fails(tmp_path):
    with pytest.raises(CheckFailed, match="--agent-doc"):
        smoke.check_agent(STACK, clients(), agent_opts(tmp_path), doc_id=None)


def test_a_document_missing_from_the_bucket_fails(tmp_path):
    with pytest.raises(CheckFailed, match="not in"):
        smoke.check_agent(STACK, clients(s3=FakeS3()), agent_opts(tmp_path), doc_id="32026R9999")


def test_the_key_is_read_from_ssm_and_never_shown(tmp_path):
    placeholder = "PLACEHOLDER-SET-ME-WITH-THE-CLI"
    ssm = FakeSSM(placeholder)
    opts = agent_opts(tmp_path, doc_id="32026R2593")
    opts.llm = None
    results = smoke.run(STACK, clients(ssm=ssm), run_id="run-1", only=["agent"], agent=opts)
    assert ssm.asked == [("/regwatch-dev/anthropic_api_key", True)]
    assert not results[0].ok
    assert placeholder not in results[0].detail
    assert "placeholder" in results[0].detail


def test_the_cost_budget_resets_per_run():
    budget = smoke.CostBudget(max_cost_usd=0.05)
    budget.cost_used = 0.05
    with pytest.raises(smoke.BudgetExceeded):
        budget.check()
    budget.reset()
    budget.check()
