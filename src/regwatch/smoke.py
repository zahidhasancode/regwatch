"""Smoke checks against the deployed stack.

The offline suite proves the code; these prove the deployed system works today.
Each check talks to the real resources `infra/main.tf` created, measures how
long it took, and passes or fails. `scripts/smoke.py` is the command line;
`make smoke` runs it after every `terraform apply`.

Production is shared with real work, so every check leaves nothing behind and
never gets in the way of a real crawl:

* **S3** writes its canary under `smoke/` and deletes that exact object version.
  A plain delete on a versioned bucket only adds a delete marker, and the canary
  would then sit there until the lifecycle rule expired it.
* **SQS** never calls ReceiveMessage on the work queue. The crawler Lambda
  consumes that queue, so a test that receives would race it, and each receive
  the test won would count towards a real message's three attempts before the
  dead-letter queue. The canary goes through the real path instead (queue,
  event source mapping, Lambda) and the check waits for the crawler's log line
  acknowledging it. The canary also asks for a one-day, one-document window, so
  a crawler too old to recognise it does the smallest crawl there is rather
  than the default 200 documents.
* **The crawler** is invoked on a one-document window over the period the
  schedule crawls, and the document it reports is then looked up in the bucket:
  the counts it returns are not taken on trust.
* **The agent** runs once, for real, on that document: the production graph and
  model, with the key read from SSM as the deployed system reads it. The run is
  capped in dollars on top of the agent's own per-run ceilings, and hitting the
  cap fails the check rather than trimming the run. The model id is then read
  back from the trace the run wrote, not from the request. The corpus it sees
  is that one document, so a smoke run reads three objects rather than indexing
  the whole bucket on every push.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .agent.llm import Budget, BudgetExceeded, LLMReply
from .sources.s3store import S3RawStore
from .telemetry.pricing import cost_usd

CHECKS = ("s3", "sqs", "dlq", "schedule", "alarms", "crawler", "agent")

# The crawler Lambda only crawls EUR-Lex (regwatch.lambdas.crawler).
CRAWLER_SOURCE = "eur-lex"

DLQ_COUNTS = (
    "ApproximateNumberOfMessages",
    "ApproximateNumberOfMessagesNotVisible",
    "ApproximateNumberOfMessagesDelayed",
)


class CheckFailed(Exception):
    """A check ran and the stack failed it."""


@dataclass(frozen=True)
class Stack:
    """The deployed resources, named the way infra/main.tf names them."""

    account: str
    region: str
    prefix: str = "regwatch-dev"

    @property
    def bucket(self) -> str:
        return f"{self.prefix}-raw-{self.account}"

    @property
    def work_queue(self) -> str:
        return f"{self.prefix}-work"

    @property
    def dlq(self) -> str:
        return f"{self.prefix}-dlq"

    @property
    def crawler(self) -> str:
        return f"{self.prefix}-crawler"

    @property
    def crawler_log_group(self) -> str:
        return f"/aws/lambda/{self.prefix}-crawler"

    @property
    def schedule(self) -> str:
        return f"{self.prefix}-crawl"

    @property
    def api_key_parameter(self) -> str:
        return f"/{self.prefix}/anthropic_api_key"

    @property
    def alarms(self) -> tuple[str, ...]:
        return (
            f"{self.prefix}-dlq-not-empty",
            f"{self.prefix}-queue-age",
            f"{self.prefix}-crawler-errors",
        )

    def redact(self, text: str) -> str:
        """Hide the account id. Workflow logs on a public repository are public."""
        return text.replace(self.account, "<account>") if self.account else text


@dataclass(frozen=True)
class Clients:
    s3: Any
    sqs: Any
    logs: Any
    scheduler: Any
    cloudwatch: Any
    lambda_: Any
    ssm: Any = None

    @classmethod
    def from_session(cls, session: Any, *, invoke_timeout_s: int) -> Clients:
        from botocore.config import Config

        # A synchronous invoke can outlast botocore's 60 s read timeout, and on
        # a timeout botocore retries, which would run the crawler twice. One
        # attempt, and a read timeout longer than the function's own.
        invoke = Config(read_timeout=invoke_timeout_s, retries={"total_max_attempts": 1})
        return cls(
            s3=session.client("s3"),
            sqs=session.client("sqs"),
            logs=session.client("logs"),
            scheduler=session.client("scheduler"),
            cloudwatch=session.client("cloudwatch"),
            lambda_=session.client("lambda", config=invoke),
            ssm=session.client("ssm"),
        )


@dataclass(frozen=True)
class Result:
    name: str
    ok: bool
    latency_ms: float
    detail: str

    def line(self) -> str:
        verdict = "PASS" if self.ok else "FAIL"
        return f"{verdict}  {self.name:<9} {self.latency_ms:>8.0f} ms  {self.detail}"


# ------------------------------------------------------------------- checks


def check_s3(stack: Stack, c: Clients, run_id: str) -> str:
    key = f"smoke/{run_id}.txt"
    body = f"regwatch smoke canary {run_id}\n".encode()
    put = c.s3.put_object(Bucket=stack.bucket, Key=key, Body=body, ContentType="text/plain")
    version = put.get("VersionId")
    pinned = {"VersionId": version} if version else {}
    try:
        got = c.s3.get_object(Bucket=stack.bucket, Key=key, **pinned)["Body"].read()
        if got != body:
            raise CheckFailed(
                f"read back {len(got)} bytes that differ from the {len(body)} written"
            )
    finally:
        c.s3.delete_object(Bucket=stack.bucket, Key=key, **pinned)
    removed = "version deleted" if version else "deleted"
    return f"put, get and delete s3://{stack.bucket}/{key} ({removed})"


def check_sqs(
    stack: Stack,
    c: Clients,
    run_id: str,
    *,
    timeout_s: float,
    poll_s: float = 3.0,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    url = c.sqs.get_queue_url(QueueName=stack.work_queue)["QueueUrl"]
    canary = {"task": "smoke", "id": run_id, "days": 1, "limit": 1}
    sent = clock()
    c.sqs.send_message(QueueUrl=url, MessageBody=json.dumps(canary))
    # Log timestamps come from AWS's clock, not ours: search from a few minutes
    # earlier. The id is unique, so a wider window cannot match anything else.
    since_ms = int((sent - 300) * 1000)
    while True:
        if _canary_logged(c.logs, stack.crawler_log_group, run_id, since_ms):
            return (
                f"canary sent to {stack.work_queue} and acknowledged by {stack.crawler} "
                f"after {clock() - sent:.1f} s"
            )
        if clock() - sent >= timeout_s:
            raise CheckFailed(
                f"{stack.crawler} did not acknowledge the canary within {timeout_s:.0f} s. "
                "If the deployed crawler predates the smoke canary, rebuild it "
                "(scripts/build_lambda.sh) and apply"
            )
        sleep(poll_s)


def _canary_logged(logs: Any, group: str, run_id: str, since_ms: int) -> bool:
    kwargs: dict[str, Any] = {
        "logGroupName": group,
        "startTime": since_ms,
        "filterPattern": f'"{run_id}"',
    }
    while True:
        page = logs.filter_log_events(**kwargs)
        if any("smoke_canary" in e.get("message", "") for e in page.get("events", [])):
            return True
        token = page.get("nextToken")
        if not token:
            return False
        kwargs["nextToken"] = token


def check_dlq(stack: Stack, c: Clients) -> str:
    url = c.sqs.get_queue_url(QueueName=stack.dlq)["QueueUrl"]
    attrs = c.sqs.get_queue_attributes(QueueUrl=url, AttributeNames=list(DLQ_COUNTS))
    total = sum(int(attrs["Attributes"].get(k, 0)) for k in DLQ_COUNTS)
    if total:
        raise CheckFailed(
            f"{total} message(s) in {stack.dlq}: documents are being dropped (docs/RUNBOOK.md)"
        )
    return f"{stack.dlq} is empty"


def check_schedule(stack: Stack, c: Clients) -> str:
    s = c.scheduler.get_schedule(Name=stack.schedule, GroupName="default")
    when = f"{s.get('ScheduleExpression', '?')} {s.get('ScheduleExpressionTimezone', '')}".strip()
    if s.get("State") != "ENABLED":
        raise CheckFailed(f"{stack.schedule} is {s.get('State')}, not ENABLED ({when})")
    return f"{stack.schedule} ENABLED, {when}"


def check_alarms(stack: Stack, c: Clients) -> str:
    page = c.cloudwatch.describe_alarms(AlarmNames=list(stack.alarms), AlarmTypes=["MetricAlarm"])
    state = {a["AlarmName"]: a["StateValue"] for a in page.get("MetricAlarms", [])}
    missing = [n for n in stack.alarms if n not in state]
    firing = [n for n in stack.alarms if state.get(n) == "ALARM"]
    if missing or firing:
        parts = []
        if missing:
            parts.append(f"missing: {', '.join(missing)}")
        if firing:
            parts.append(f"in ALARM: {', '.join(firing)}")
        raise CheckFailed("; ".join(parts))
    return ", ".join(f"{n.removeprefix(stack.prefix + '-')} {state[n]}" for n in stack.alarms)


def check_crawler(
    stack: Stack, c: Clients, *, days: int, found: dict[str, str] | None = None
) -> str:
    resp = c.lambda_.invoke(
        FunctionName=stack.crawler,
        InvocationType="RequestResponse",
        Payload=json.dumps({"days": days, "limit": 1}).encode(),
    )
    raw = resp["Payload"].read()
    out = json.loads(raw) if raw else None
    if resp.get("FunctionError"):
        message = out.get("errorMessage") if isinstance(out, dict) else out
        raise CheckFailed(f"{stack.crawler} raised: {message}")
    if not isinstance(out, dict):
        raise CheckFailed(f"{stack.crawler} returned {out!r}, not a crawl summary")

    if out.get("failed"):
        raise CheckFailed(f"{out['failed']} document fetch(es) failed: {_counts(out)}")
    if not out.get("discovered"):
        raise CheckFailed(
            f"EUR-Lex listed no documents for {out.get('since')}..{out.get('until')}; "
            "widen --crawl-days"
        )
    if out.get("downloaded", 0) + out.get("not_modified", 0) != 1:
        raise CheckFailed(f"expected one document handled, got {_counts(out)}")
    doc_ids = out.get("doc_ids")
    if doc_ids is None:
        raise CheckFailed(
            "the deployed crawler does not report doc_ids, so it predates this check; "
            "rebuild it (scripts/build_lambda.sh) and apply"
        )

    store = S3RawStore(bucket=stack.bucket, client=c.s3)
    for doc_id in doc_ids:
        digest = store.current_hash(CRAWLER_SOURCE, doc_id)
        if not digest or not store.has(CRAWLER_SOURCE, doc_id, digest):
            raise CheckFailed(f"{doc_id} was reported handled but is not in {stack.bucket}")
    if found is not None and doc_ids:
        found["doc_id"] = doc_ids[0]
    outcome = "fetched" if out.get("downloaded") else "unchanged since last fetch (304)"
    return f"{', '.join(doc_ids)} {outcome}, and present in the bucket"


@dataclass
class CostBudget(Budget):
    """The agent's own per-run ceilings, plus one in dollars.

    Checked before each call, like the others, and raised the same way: the
    graph stops, and the run ends as `budget_exceeded`, which this check fails.
    One call can still overshoot by its own cost, so the recorded cost is also
    compared with the cap after the run.
    """

    max_cost_usd: float = 0.0
    cost_used: float = 0.0

    def check(self) -> None:
        super().check()
        if self.cost_used >= self.max_cost_usd:
            raise BudgetExceeded(
                f"cost ceiling reached (${self.cost_used:.4f} of ${self.max_cost_usd:.2f})"
            )

    def record(self, reply: LLMReply) -> None:
        super().record(reply)
        self.cost_used += cost_usd(
            reply.model,
            tokens_in=reply.tokens_in,
            tokens_out=reply.tokens_out,
            cache_write_tokens=reply.cache_write_tokens,
            cache_read_tokens=reply.cache_read_tokens,
        )

    def reset(self) -> None:
        super().reset()
        self.cost_used = 0.0


@dataclass
class OneDocumentStore:
    """The bucket, narrowed to one document, for the corpus the agent searches.

    The production corpus indexes every stored document; on every push that
    would be about three reads per document. Retrieval for a brief is scoped to
    the document being assessed anyway, so the smoke run loses nothing it uses.
    """

    store: S3RawStore
    source: str
    doc_id: str

    def iter_documents(self, source: str | None = None) -> Iterator[dict[str, Any]]:
        meta = self.store.metadata(self.source, self.doc_id)
        if meta:
            yield meta

    def get(self, source: str, doc_id: str, sha256: str | None = None) -> bytes | None:
        return self.store.get(source, doc_id, sha256)


@dataclass
class AgentSmoke:
    """What the agent check needs beyond the stack: settings the CLI owns."""

    cap_usd: float
    model: str
    profile: Path
    trace: Path
    doc_id: str | None = None
    #: Tests pass a scripted model; None means the real one, keyed from SSM.
    llm: Any = None


def check_agent(stack: Stack, c: Clients, opts: AgentSmoke, *, doc_id: str | None) -> str:
    from .agent.graph import AgentConfig, build_agent, outcome
    from .agent.llm import AnthropicLLM, api_key_from_ssm
    from .corpus import Corpus
    from .profiles import company_view, load_profile
    from .telemetry import JsonlSink, Recorder
    from .telemetry.recorder import load_runs

    if not doc_id:
        raise CheckFailed(
            "no document to run on: the crawler check did not confirm one; pass --agent-doc"
        )
    llm = opts.llm
    if llm is None:
        # Read as the deployed system reads it. The key is never printed: the
        # checks in api_key_from_ssm report its length, not its value.
        key = api_key_from_ssm(stack.api_key_parameter, client=c.ssm)
        llm = AnthropicLLM(model=opts.model, api_key=key)

    store = OneDocumentStore(S3RawStore(bucket=stack.bucket, client=c.s3), CRAWLER_SOURCE, doc_id)
    corpus = Corpus(store=store)
    docs = corpus.documents(limit=1)
    if not docs:
        raise CheckFailed(f"{doc_id} is not in {stack.bucket}")
    doc = docs[0]

    opts.trace.parent.mkdir(parents=True, exist_ok=True)
    rec = Recorder(JsonlSink(opts.trace))
    budget = CostBudget(max_cost_usd=opts.cap_usd)
    # The configuration scripts/run_agent.py runs in production.
    config = AgentConfig(
        mode="specialists", triage_model=llm.model, draft_model=llm.model, budget=budget
    )
    agent = build_agent(llm=llm, corpus=corpus, recorder=rec, config=config)
    profile = load_profile(opts.profile)
    state = agent.run(
        {
            "document_id": doc["doc_id"],
            "title": doc.get("title", ""),
            "published": doc.get("published", ""),
        },
        company_view(profile),
        thread_id=f"smoke-{doc['doc_id']}-{profile['id']}",
    )
    ended = outcome(state)
    if ended == "budget_exceeded":
        raise CheckFailed(f"the run hit its cap and was stopped: {state.get('error')}")

    # Confirm from what the run wrote, not from what was asked for.
    run_id = getattr(rec.last_run, "run_id", None)
    written = [r for r in load_runs(opts.trace) if r.get("run_id") == run_id]
    if not written:
        raise CheckFailed(f"no trace for run {run_id} in {opts.trace}")
    run = written[-1]
    calls = [s for s in run.get("steps", []) if s.get("kind") == "llm"]
    if not calls:
        raise CheckFailed("the trace records no model call")
    models = sorted({str(s.get("model")) for s in calls})
    fake = [m for m in models if m in {"", "None", "mock"} or not m.startswith("claude-")]
    if fake:
        raise CheckFailed(f"the trace records {', '.join(models)}, not a real Claude model id")
    failed = [s["name"] for s in run.get("steps", []) if s.get("status") != "ok"]
    if run.get("status") != "ok" or failed:
        raise CheckFailed(
            f"run {run.get('status')}, failed steps: {failed or '-'}: {run.get('error')}"
        )
    cost = float(run.get("cost_usd") or 0.0)
    if cost <= 0:
        raise CheckFailed("the trace records no cost, so no billed call was made")
    if cost > opts.cap_usd:
        raise CheckFailed(f"cost ${cost:.4f} is over the ${opts.cap_usd:.2f} cap")
    tokens = int(run.get("tokens_in", 0)) + int(run.get("tokens_out", 0))
    return (
        f"{doc['doc_id']} {ended} on {', '.join(models)}: {len(calls)} call(s), "
        f"{tokens} tokens, ${cost:.4f} (cap ${opts.cap_usd:.2f}), "
        f"{float(run.get('latency_ms', 0)) / 1000:.1f} s"
    )


def _counts(out: dict[str, Any]) -> str:
    keys = ("discovered", "downloaded", "not_modified", "failed")
    return ", ".join(f"{k}={out.get(k)}" for k in keys)


# ------------------------------------------------------------------- runner


def run(
    stack: Stack,
    clients: Clients,
    *,
    run_id: str,
    only: Iterable[str] = CHECKS,
    canary_timeout_s: float = 120.0,
    crawl_days: int = 10,
    agent: AgentSmoke | None = None,
    on_result: Callable[[Result], None] = lambda r: None,
    sleep: Callable[[float], None] = time.sleep,
) -> list[Result]:
    """Run the selected checks in order. Every check runs even if one fails."""
    found: dict[str, str] = {}

    def agent_check() -> str:
        if agent is None:
            raise CheckFailed("no agent settings given")
        return check_agent(stack, clients, agent, doc_id=agent.doc_id or found.get("doc_id"))

    checks: dict[str, Callable[[], str]] = {
        "s3": lambda: check_s3(stack, clients, run_id),
        "sqs": lambda: check_sqs(stack, clients, run_id, timeout_s=canary_timeout_s, sleep=sleep),
        "dlq": lambda: check_dlq(stack, clients),
        "schedule": lambda: check_schedule(stack, clients),
        "alarms": lambda: check_alarms(stack, clients),
        "crawler": lambda: check_crawler(stack, clients, days=crawl_days, found=found),
        "agent": agent_check,
    }
    selected = list(only)
    unknown = [n for n in selected if n not in checks]
    if unknown:
        raise ValueError(f"unknown check(s): {', '.join(unknown)}; choose from {', '.join(CHECKS)}")

    results: list[Result] = []
    for name in selected:
        start = time.perf_counter()
        try:
            detail, ok = checks[name](), True
        except Exception as exc:  # noqa: BLE001 - every failure is reported, none is fatal
            detail, ok = (str(exc) or type(exc).__name__), False
            if not isinstance(exc, CheckFailed):
                detail = f"{type(exc).__name__}: {detail}"
        result = Result(name, ok, (time.perf_counter() - start) * 1000, stack.redact(detail))
        results.append(result)
        on_result(result)
    return results
