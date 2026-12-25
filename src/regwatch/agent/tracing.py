"""Optional LangSmith tracing of agent runs, redacted before anything leaves.

Off unless `LANGSMITH_TRACING=true`. With it on, each document's run is one
trace in LangSmith: the LangGraph nodes, the parallel specialists under them,
and one LLM span per model call carrying that call's tokens and cost. The key
comes from `LANGSMITH_API_KEY` if set, otherwise from the SSM parameter beside
the Anthropic key (`REGWATCH_LANGSMITH_KEY_PARAM`, default
`/regwatch-dev/langsmith_api_key`). It is passed to the client and nowhere
else: not into the environment, not into a log.

Three decisions, each made so a mistake cannot ship regwatch's data:

**regwatch decides, not the environment.** LangChain and LangGraph trace by
themselves when the SDK's switch is in the environment, with a client that
sends inputs and outputs as they are. A `LANGCHAIN_TRACING_V2=true` left in the
shell from another project would then ship the company profile and the source
text. So every graph invocation runs inside `Tracing.scope`, which either traces
through the redacting client below or turns tracing off for that block,
whatever the environment says. `Tracing()` is off; only the entry points build
one from the environment.

**Shape, not content.** Inputs, outputs and metadata pass through an allow-list
before they leave. Ids, verdicts, flags, counts and scores are sent; every other
value is replaced by its size, such as `[redacted: 1834 chars]`. The company
profile is never walked into, so no field of it can match the allow-list by
accident. Objects the allow-list does not know, such as LangGraph's `Send`
(whose payload holds the profile and the sources), are replaced by their type.
What is sent and what is not is listed in the README.

**The telemetry stays the source of every cost figure.** The LLM spans carry
the tokens the provider reported and the cost `telemetry/pricing.py` derived
from them, the same numbers the run record holds. LangSmith shows regwatch's
figures; it does not compute its own. `scripts/reconcile_trace.py` checks one
run against the other.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

#: The switch. LangSmith's own name for it; regwatch reads no other.
SWITCH = "LANGSMITH_TRACING"
KEY_ENV = "LANGSMITH_API_KEY"
PROJECT_ENV = "LANGSMITH_PROJECT"
#: Only needed for an account outside LangSmith's US region; a key is tied to
#: the region it was created in.
ENDPOINT_ENV = "LANGSMITH_ENDPOINT"
KEY_PARAM_ENV = "REGWATCH_LANGSMITH_KEY_PARAM"
DEFAULT_KEY_PARAMETER = "/regwatch-dev/langsmith_api_key"
DEFAULT_PROJECT = "regwatch"

#: Values that have stood in for a key. The second is the example in the
#: setup notes, the kind of thing that gets pasted into SSM verbatim.
PLACEHOLDER_KEYS = frozenset({"", "lsv2_...", "PLACEHOLDER-SET-ME-WITH-THE-CLI"})


class TracingKeyError(RuntimeError):
    """The LangSmith key is missing or a placeholder. The message never holds it."""


def check_api_key(value: str | None, *, source: str) -> str:
    """Return the key if it looks like one, else raise without echoing it."""
    key = (value or "").strip()
    if (
        key in PLACEHOLDER_KEYS
        or "..." in key
        or not key.startswith(("lsv2_", "ls__"))
        or len(key) < 40
    ):
        raise TracingKeyError(
            f"The LangSmith API key from {source} is missing or a placeholder "
            f"({len(key)} characters), not a real key."
        )
    return key


def api_key_from_ssm(name: str = DEFAULT_KEY_PARAMETER, *, client: Any = None) -> str:
    """Read the key from SSM Parameter Store. `client` is a boto3 SSM client;
    tests pass a stub."""
    if client is None:  # pragma: no cover - needs AWS credentials
        import boto3

        client = boto3.client("ssm")
    value = client.get_parameter(Name=name, WithDecryption=True)["Parameter"]["Value"]
    return check_api_key(value, source=f"SSM parameter {name}")


# ------------------------------------------------------------------ redaction

#: Keys whose values may leave, when they are short scalars or lists of them:
#: ids, verdicts, flags, counts, scores. Anything not named here is replaced by
#: its shape. Adding a key here is a decision to send it; the README lists them.
KEEP = frozenset(
    {
        # which document, which sources. Not a chunk's `citation`: for the
        # BOE it carries the section's heading ("Primero. Aprobación del
        # Acuerdo..."), which is the document's text. Found by checking what
        # LangSmith stored from the first real traced run, 2026-12-12.
        "document_id",
        "doc_id",
        "citations",
        "published",
        "score",
        # who assessed it and what they voted
        "specialist",
        "relevant",
        "maybe_relevant",
        "in_scope",
        "confidence",
        "policy",
        "votes_for",
        "votes_against",
        "out_of_scope",
        "disagreed",
        "sound",
        "severity",
        # where the run ended
        "repairs",
        "approve",
        "approved",
        "status",
        "outcome",
        "variant",
        "panel",
        "model",
    }
)

#: Never walked into, whatever their contents: the company profile's fields are
#: the company's to name, and one could collide with a key above.
OPAQUE = frozenset({"company"})

#: The longest string an allow-listed key may send. Ids and verdicts are short;
#: a long value under a kept key is text that should not be there.
MAX_KEPT_CHARS = 80
MAX_DEPTH = 8


def _shape(value: Any) -> Any:
    """What a redacted value is replaced with: its size, never its content."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return f"[redacted: {len(value)} chars]"
    if isinstance(value, Mapping):
        return f"[redacted: {len(value)} keys]"
    if isinstance(value, list | tuple):
        return f"[redacted: {len(value)} items]"
    if isinstance(value, int | float):
        return "[redacted: number]"
    return f"[redacted: {type(value).__name__}]"


def _kept(value: Any) -> bool:
    if value is None or isinstance(value, bool | int | float):
        return True
    return isinstance(value, str) and len(value) <= MAX_KEPT_CHARS


def redact(value: Any, key: str | None = None, depth: int = 0) -> Any:
    """Inputs or outputs as they may leave: structure and allow-listed scalars.

    Dicts and lists are walked, so a trace still shows which sources were
    retrieved and how each specialist voted. A list inherits its key, so the
    items of `citations` are kept and the items of `context` are walked.
    """
    if key in OPAQUE or depth > MAX_DEPTH:
        return _shape(value)
    if isinstance(value, Mapping):
        return {str(k): redact(v, str(k), depth + 1) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [redact(v, key, depth + 1) for v in value]
    if key in KEEP and _kept(value):
        return value
    return _shape(value)


#: Metadata keys that may leave. LangGraph adds the node and step; LangSmith
#: adds `ls_*` and `usage_metadata` (an LLM span's tokens and cost live in its
#: metadata, so a blanket `LANGSMITH_HIDE_METADATA=true` would hide them too).
#: Dropped, among others: `thread_id`, which names the company, and the
#: `LANGSMITH_*` variables the SDK copies from the environment.
META_KEEP = frozenset(
    {
        "variant",
        "panel",
        "document_id",
        "model",
        "regwatch_run_id",
        "usage_metadata",
        "revision_id",
        "checkpoint_ns",
    }
)
META_PREFIXES = ("langgraph_", "ls_")


def redact_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Metadata as it may leave: allow-listed keys only, the rest dropped."""
    return {k: v for k, v in metadata.items() if k in META_KEEP or str(k).startswith(META_PREFIXES)}


_EXCEPTION_NAME = re.compile(r"\s*([A-Za-z_][\w.]*)")


def redact_error(error: str | None) -> str | None:
    """A failed run's error as it may leave: the exception's type, nothing else.

    The error is `repr(exception)` and a traceback, and an exception can carry
    data. LangGraph's approval pause is one: it ends the approval node with a
    `GraphInterrupt` whose repr holds the brief and the reasons for it. The
    local run record keeps the full message.
    """
    if not error:
        return error
    match = _EXCEPTION_NAME.match(error)
    name = match.group(1) if match else "error"
    return f"{name} [message redacted: {len(error)} chars]"


def make_client(api_key: str, *, api_url: str | None = None, **options: Any) -> Any:
    """A LangSmith client that redacts every run it sends.

    The SDK's hide hooks cover inputs, outputs and metadata, not a run's error,
    which only its anonymizer reaches; and an anonymizer, once set, replaces
    the hide hooks. So the error goes through `redact_error` by overriding the
    method the SDK calls for it. The tests send a run through this client to a
    capturing session and check the bytes, so an SDK that stops calling it
    fails them rather than leaking quietly. `options` go to the client as they
    are; the tests use them for that session.
    """
    from langsmith import Client

    class RedactingClient(Client):
        def _hide_run_error(self, error: Any) -> Any:
            return redact_error(error)

    return RedactingClient(
        api_key=api_key,
        api_url=api_url,
        hide_inputs=redact,
        hide_outputs=redact,
        hide_metadata=redact_metadata,
        **options,
    )


# --------------------------------------------------------------------- spans


def tags(variant: str, panel: str) -> list[str]:
    """How a run is found in the LangSmith UI: by variant and by panel."""
    return [f"variant:{variant}", f"panel:{panel}"]


def provider(model: str) -> str:
    if model.startswith(("eu.anthropic.", "us.anthropic.", "anthropic.")):
        return "amazon_bedrock"
    if model.startswith("claude"):
        return "anthropic"
    return "regwatch"


def usage_metadata(
    *,
    tokens_in: int,
    tokens_out: int,
    cache_read_tokens: int,
    cache_write_tokens: int,
    input_cost: float,
    output_cost: float,
) -> dict[str, Any]:
    """One call's usage in LangSmith's terms.

    LangSmith counts cache reads and writes inside `input_tokens`; Anthropic,
    and so the run record's `tokens_in`, does not. They are added here, so with
    prompt caching LangSmith's input count is `tokens_in` plus the cache tokens
    and the totals agree.
    """
    tokens_input = tokens_in + cache_read_tokens + cache_write_tokens
    return {
        "input_tokens": tokens_input,
        "output_tokens": tokens_out,
        "total_tokens": tokens_input + tokens_out,
        "input_token_details": {
            "cache_read": cache_read_tokens,
            "cache_creation": cache_write_tokens,
        },
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": input_cost + output_cost,
    }


@dataclass
class Span:
    """An LLM call's span, or nothing when tracing is off."""

    run: Any = None

    def record(self, reply: Any) -> None:
        """The reply's usage, priced by the same table the run record uses."""
        if self.run is None:
            return
        from ..telemetry.pricing import cost_usd

        input_cost = cost_usd(
            reply.model,
            tokens_in=reply.tokens_in,
            cache_read_tokens=reply.cache_read_tokens,
            cache_write_tokens=reply.cache_write_tokens,
        )
        self.run.set(
            metadata={"ls_provider": provider(reply.model), "ls_model_name": reply.model},
            usage_metadata=usage_metadata(
                tokens_in=reply.tokens_in,
                tokens_out=reply.tokens_out,
                cache_read_tokens=reply.cache_read_tokens,
                cache_write_tokens=reply.cache_write_tokens,
                input_cost=input_cost,
                output_cost=cost_usd(reply.model, tokens_out=reply.tokens_out),
            ),
            outputs={"text": reply.text},
        )


@dataclass(frozen=True)
class Tracing:
    """Whether runs go to LangSmith, and through which client.

    `Tracing()` is off, and actively so: inside its scope nothing is traced,
    whatever the environment says.
    """

    client: Any = None
    project: str = DEFAULT_PROJECT

    @property
    def enabled(self) -> bool:
        return self.client is not None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, *, ssm: Any = None) -> Tracing:
        """On if `LANGSMITH_TRACING=true`, with the key from the environment or
        SSM. A switch that is on with no usable key raises: tracing that was
        asked for and silently not done would look like it worked."""
        env = os.environ if env is None else env
        if env.get(SWITCH, "").strip().lower() != "true":
            return cls()
        if env.get(KEY_ENV):
            key = check_api_key(env[KEY_ENV], source=KEY_ENV)
        else:
            key = api_key_from_ssm(env.get(KEY_PARAM_ENV) or DEFAULT_KEY_PARAMETER, client=ssm)
        return cls(
            client=make_client(key, api_url=env.get(ENDPOINT_ENV) or None),
            project=env.get(PROJECT_ENV) or DEFAULT_PROJECT,
        )

    def describe(self) -> str:
        if not self.enabled:
            return "off"
        return f"on, project {self.project!r}, redacted (see README)"

    @contextmanager
    def scope(
        self,
        *,
        variant: str,
        panel: str,
        document_id: str = "",
        regwatch_run_id: str | None = None,
    ) -> Iterator[str | None]:
        """Trace everything inside as one LangSmith trace, or nothing at all.

        Yields the trace id, which the run record keeps so the two can be
        joined; None when tracing is off.
        """
        import langsmith as ls

        if self.client is None:
            with ls.tracing_context(enabled=False):
                yield None
            return
        meta: dict[str, Any] = {"variant": variant, "panel": panel, "document_id": document_id}
        if regwatch_run_id:
            meta["regwatch_run_id"] = regwatch_run_id
        with ls.tracing_context(
            enabled=True,
            client=self.client,
            project_name=self.project,
            tags=tags(variant, panel),
            metadata=meta,
        ):
            with ls.trace(
                "regwatch",
                run_type="chain",
                inputs={"document_id": document_id, "variant": variant, "panel": panel},
            ) as root:
                yield str(root.trace_id)

    @contextmanager
    def llm(self, step: str, *, system: str, user: str) -> Iterator[Span]:
        """One model call as an LLM span under the current node. The prompts
        are handed to the redactor, which sends their length only."""
        if self.client is None:
            yield Span()
            return
        import langsmith as ls

        with ls.trace(step, run_type="llm", inputs={"system": system, "user": user}) as run:
            yield Span(run)

    def flush(self) -> None:
        """Send what is queued. The SDK sends in the background, and a script
        that exits first loses the tail of its last trace."""
        if self.client is None:
            return
        try:
            from langchain_core.tracers.langchain import wait_for_all_tracers

            wait_for_all_tracers()
        except ImportError:  # pragma: no cover - langchain-core comes with langgraph
            pass
        self.client.flush()


# -------------------------------------------------------------- reconciliation


@dataclass
class StepTotals:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, *, input_tokens: int, output_tokens: int, cost_usd: float) -> None:
        self.calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cost_usd += cost_usd

    def agrees(self, other: StepTotals, *, cost_tolerance: float = 1e-6) -> bool:
        return (
            self.calls == other.calls
            and self.input_tokens == other.input_tokens
            and self.output_tokens == other.output_tokens
            and abs(self.cost_usd - other.cost_usd) <= cost_tolerance
        )


@dataclass
class Reconciliation:
    """One run's model calls, step by step, as the run record and LangSmith
    each counted them. Input tokens are in LangSmith's terms on both sides:
    cache reads and writes included."""

    local: dict[str, StepTotals]
    traced: dict[str, StepTotals]

    @property
    def steps(self) -> list[str]:
        return sorted(set(self.local) | set(self.traced))

    def disagreements(self) -> list[str]:
        empty = StepTotals()
        return [
            s for s in self.steps if not self.local.get(s, empty).agrees(self.traced.get(s, empty))
        ]

    @property
    def agrees(self) -> bool:
        return not self.disagreements()

    def total(self, side: str) -> StepTotals:
        out = StepTotals(calls=0)
        for t in getattr(self, side).values():
            out.calls += t.calls
            out.input_tokens += t.input_tokens
            out.output_tokens += t.output_tokens
            out.cost_usd += t.cost_usd
        return out


def reconcile(
    local_run: Mapping[str, Any], traced_llm_runs: list[Mapping[str, Any]]
) -> Reconciliation:
    """Compare a run record (a line of runs.jsonl) with its trace's LLM runs.

    `traced_llm_runs` are dicts with `name`, `input_tokens`, `output_tokens`
    and `total_cost`, as LangSmith reports them back, not as they were sent:
    the point is to check what LangSmith made of the numbers.
    """
    local: dict[str, StepTotals] = {}
    for step in local_run.get("steps", []):
        # A call that failed is a step with no usage here, and an LLM run with
        # an error and no usage there: counted on both sides.
        if step.get("kind") != "llm":
            continue
        local.setdefault(step["name"], StepTotals()).add(
            input_tokens=int(step.get("tokens_in", 0))
            + int(step.get("cache_read_tokens", 0))
            + int(step.get("cache_write_tokens", 0)),
            output_tokens=int(step.get("tokens_out", 0)),
            cost_usd=float(step.get("cost_usd", 0.0)),
        )
    traced: dict[str, StepTotals] = {}
    for run in traced_llm_runs:
        traced.setdefault(str(run["name"]), StepTotals()).add(
            input_tokens=int(run.get("input_tokens") or 0),
            output_tokens=int(run.get("output_tokens") or 0),
            cost_usd=float(run.get("total_cost") or 0.0),
        )
    return Reconciliation(local=local, traced=traced)
