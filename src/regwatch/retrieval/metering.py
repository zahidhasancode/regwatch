"""Paid calls, counted where they are made.

Every Bedrock call this package makes goes through one of the two wrappers here.
They sit between the LlamaIndex integration and the boto3 client: the
integration keeps its own request formatting, which follows upstream API
changes, and the project keeps the one thing the integration throws away — how
much was used. Titan returns `inputTextTokenCount` on every response and the
integration discards it; the Rerank API is billed per search unit, one call of
up to 100 documents, and reports no usage at all.

When a run is active (the agent's, or the eval harness's) each call is also
recorded as a telemetry step, so the cost of a document end to end includes
retrieval and not only the model calls. Outside a run (building the index) the
`Meter` on each wrapper is the record.

Only boto3 is needed here, so this module is importable without the retrieval
extra and is tested in the core CI job.
"""

from __future__ import annotations

import io
import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from ..telemetry import Recorder, StepKind
from ..telemetry.pricing import cost_usd, rerank_cost_usd
from ..telemetry.recorder import NoActiveRunError

if TYPE_CHECKING:
    from ..telemetry.recorder import _StepHandle

# Documents per search unit, per the Bedrock rerank pricing page.
DOCUMENTS_PER_SEARCH_UNIT = 100


def run_is_active() -> bool:
    """Whether a telemetry run is open. The recorder's current run is
    process-wide, so a step recorded here lands in whichever run is open: the
    agent's when it retrieves, the harness's in an eval."""
    try:
        return Recorder().current is not None
    except NoActiveRunError:
        return False


@contextmanager
def paid_step(name: str, model: str) -> Iterator[_StepHandle | None]:
    """A telemetry step if a run is active, otherwise nothing."""
    if not run_is_active():
        yield None
        return
    with Recorder().step(name, StepKind.RETRIEVAL, model=model) as step:
        yield step


@dataclass
class Meter:
    """Running totals for one client. Read after an index build for its cost."""

    calls: int = 0
    tokens: int = 0
    search_units: int = 0
    cost_usd: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["cost_usd"] = round(self.cost_usd, 6)
        return out


class BudgetExceeded(RuntimeError):
    """A metered client refused a call because its budget is spent."""


class MeteredBedrockRuntime:
    """A `bedrock-runtime` client whose `invoke_model` counts embedding tokens.

    The response body is a stream that can be read once, so it is read here,
    the token count taken from it, and a fresh stream handed back to the caller.

    With `budget_usd`, a call is refused once the reported spend reaches it, so
    an estimate that was wrong costs at most one call more than the budget,
    not the whole job.
    """

    def __init__(self, client: Any, *, budget_usd: float | None = None):
        self._client = client
        self.meter = Meter()
        self.budget_usd = budget_usd

    def invoke_model(self, **kwargs: Any) -> dict[str, Any]:
        model = kwargs.get("modelId", "")
        if self.budget_usd is not None and self.meter.cost_usd >= self.budget_usd:
            raise BudgetExceeded(
                f"${self.meter.cost_usd:.6f} spent of a ${self.budget_usd:.4f} budget "
                f"after {self.meter.calls} calls; stopped before the next one"
            )
        with paid_step("retrieve:embed", model) as step:
            response = self._client.invoke_model(**kwargs)
            raw = response["body"].read()
            tokens = int(json.loads(raw).get("inputTextTokenCount") or 0)
            # Priced before anything is recorded: an unpriced model raises here
            # rather than being reported as free.
            cost = cost_usd(model, tokens_in=tokens)
            self.meter.calls += 1
            self.meter.tokens += tokens
            self.meter.cost_usd += cost
            if step is not None:
                step.usage(tokens_in=tokens, model=model)
        return {**response, "body": io.BytesIO(raw)}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def model_from_arn(arn: str) -> str:
    """`arn:aws:bedrock:eu-central-1::foundation-model/amazon.rerank-v1:0` -> the id."""
    return arn.rsplit("/", 1)[-1]


class MeteredRerankClient:
    """A `bedrock-agent-runtime` client whose `rerank` counts search units.

    Units are computed from the request, since the response carries no usage:
    one per started block of 100 documents. Bedrock's CloudWatch `SearchUnits`
    metric is the check on this arithmetic.
    """

    def __init__(self, client: Any):
        self._client = client
        self.meter = Meter()

    def rerank(self, **kwargs: Any) -> dict[str, Any]:
        config = kwargs.get("rerankingConfiguration", {})
        arn = config.get("bedrockRerankingConfiguration", {}).get("modelConfiguration", {})
        model = model_from_arn(arn.get("modelArn", ""))
        documents = len(kwargs.get("sources", []))
        units = max(1, math.ceil(documents / DOCUMENTS_PER_SEARCH_UNIT))

        with paid_step("retrieve:rerank", model) as step:
            response = self._client.rerank(**kwargs)
            cost = rerank_cost_usd(model, units)
            self.meter.calls += 1
            self.meter.search_units += units
            self.meter.cost_usd += cost
            if step is not None:
                step.charge(cost, search_units=units, documents=documents)
        return response

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)
