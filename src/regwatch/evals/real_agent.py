"""The real agent, as the eval harness calls it.

The harness owns the run and the recorder; the graph's nodes record their steps
into whatever recorder the graph was built with. So the graph is built against
the harness's recorder, once per suite, and invoked directly rather than through
`Agent.run`, which would open a second run inside the harness's.

What counts as the agent's answer is what reaches a person: a document is
"relevant" only if a brief got to the approval queue. A brief the citation check
refused after its repair never reaches anyone, so it is a miss, and it is
reported as its own failure kind rather than hidden as a yes.
"""

from __future__ import annotations

import importlib.util
import uuid
from dataclasses import dataclass, field, replace
from typing import Any

from ..agent.graph import Agent, AgentConfig, build_agent, initial_state, outcome
from ..agent.llm import LLM, Budget, BudgetExceeded, LLMReply
from ..agent.tracing import Tracing
from ..telemetry import Recorder
from ..telemetry.pricing import cost_usd

#: The variants step 3 compares. Each changes one thing against `specialists`,
#: the configuration production runs, except `single`, which is the baseline
#: the whole multi-agent design has to beat.
VARIANTS: dict[str, dict[str, Any]] = {
    "single": {"mode": "single"},
    "specialists": {},
    "route_all": {"route_all": True},
    "no-self-correction": {"self_correct": False},
    "use_critic": {"use_critic": True},
    "majority": {"aggregation": "majority"},
    # Step 6: the same panel run by CrewAI instead of LangGraph's fan-out.
    "crewai": {"crew": "crewai"},
}

#: Variants that need an optional extra, and the package that extra installs.
NEEDS_EXTRA: dict[str, str] = {"crewai": "crewai"}


def installed(variant: str) -> bool:
    """Whether a variant's optional dependency is importable here."""
    package = NEEDS_EXTRA.get(variant)
    return package is None or importlib.util.find_spec(package) is not None


def default_variants() -> tuple[list[str], list[str]]:
    """The variants a run with no --variants covers, and those it leaves out.

    A variant whose extra is not installed is left out and named, rather than
    failing a run of the others, so step 3's report does not start needing
    CrewAI. Asking for it by name still fails, before anything is spent.
    """
    run = [v for v in VARIANTS if installed(v)]
    return run, [v for v in VARIANTS if v not in run]


class SpendCapReached(RuntimeError):
    """The evaluation spent what it was allowed to. Raised before a call."""


@dataclass
class CappedLLM:
    """Wraps a model and stops the whole evaluation at a spend ceiling.

    The per-run `Budget` stops one runaway document. This stops a whole
    suite of suites, which is what a typo in a loop over variants would
    otherwise turn into.
    """

    inner: LLM
    cap_usd: float
    spent_usd: float = 0.0
    calls: int = 0

    @property
    def model(self) -> str:
        return self.inner.model

    def complete(self, system: str, user: str, *, max_tokens: int = 1024) -> LLMReply:
        if self.spent_usd >= self.cap_usd:
            raise SpendCapReached(f"spent ${self.spent_usd:.4f} of a ${self.cap_usd:.2f} cap")
        reply = self.inner.complete(system, user, max_tokens=max_tokens)
        self.calls += 1
        self.spent_usd += cost_usd(
            reply.model,
            tokens_in=reply.tokens_in,
            tokens_out=reply.tokens_out,
            cache_read_tokens=reply.cache_read_tokens,
            cache_write_tokens=reply.cache_write_tokens,
        )
        return reply


def variant_config(name: str, *, model: str) -> AgentConfig:
    """The AgentConfig for one named variant, every step on `model`."""
    if name not in VARIANTS:
        raise KeyError(f"unknown variant {name!r}; known: {', '.join(VARIANTS)}")
    base = AgentConfig(triage_model=model, draft_model=model)
    return replace(base, budget=Budget(), **VARIANTS[name])


@dataclass
class GraphAgent:
    """An `AgentFn` for `run_suite`, backed by the compiled LangGraph agent."""

    llm: LLM
    config: AgentConfig
    corpus: Any = None
    variant: str = "specialists"
    #: LangSmith tracing, tagged with this variant. Off unless given.
    tracing: Tracing = field(default_factory=Tracing)
    _built: dict[int, Agent] = field(default_factory=dict, repr=False)

    def _agent(self, rec: Recorder) -> Agent:
        agent = self._built.get(id(rec))
        if agent is None:
            agent = build_agent(
                llm=self.llm,
                corpus=self.corpus,
                recorder=rec,
                config=self.config,
                tracing=self.tracing,
            )
            self._built = {id(rec): agent}
        return agent

    def __call__(self, task_input: dict[str, Any], rec: Recorder) -> dict[str, Any]:
        agent = self._agent(rec)
        agent.config.budget.reset()
        doc_id = str(task_input.get("document_id", ""))
        document = {
            "document_id": doc_id,
            "title": task_input.get("title", ""),
            "published": task_input.get("published", ""),
        }
        # A fresh thread per call: the checkpointer must not resume an earlier
        # variant's paused run of the same document.
        thread = f"eval-{self.variant}-{doc_id}-{uuid.uuid4().hex[:8]}"
        try:
            with agent.traced(doc_id, variant=self.variant):
                state = agent.app.invoke(
                    initial_state(document, task_input.get("company", {})),
                    config={"configurable": {"thread_id": thread}},
                )
        except BudgetExceeded as exc:
            return {"relevant": None, "outcome": "budget_exceeded", "error": str(exc)}
        return to_result(state)


def to_result(state: dict[str, Any]) -> dict[str, Any]:
    """The graph's final state, as the graders read it."""
    ended = outcome(state)
    delivered = ended == "awaiting_approval"
    return {
        "relevant": delivered,
        "outcome": ended,
        "citations": list(state.get("citations", [])) if delivered else [],
        "brief": state.get("brief", "") if delivered else "",
        "source_text": [c.get("text", "") for c in state.get("context", [])],
        "verdict": state.get("verdict", {}),
        "cite_errors": list(state.get("cite_errors", [])),
    }
