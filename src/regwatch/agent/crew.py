"""The specialist panel as a CrewAI crew: the same assessors, another framework.

The graph in graph.py owns everything around the panel: triage, retrieval, the
router, the aggregator, drafting, the citation check and the approval pause.
With `AgentConfig(crew="crewai")` only the panel changes. The specialists the
router picked become CrewAI agents, one task each, and their answers become
the findings the aggregator already reads. A comparison of the two runs is then
a comparison of the frameworks, not of two pipelines.

Three things stay ours, on purpose:

- **The router.** Which specialists sit on the panel is the same keyword prior.
- **The vote count.** CrewAI's hierarchical process would give it to a manager
  model. A model does not get to decide how its colleagues' votes are counted.
- **The model call.** Every call CrewAI makes goes through `complete`, the same
  budgeted, recorded call the LangGraph panel makes. Its cost and tokens are in
  the trace, and so is every retry CrewAI makes on its own: an assessor's second
  call is recorded as attempt 2, so it counts in the run's retries.

How CrewAI 1.6 behaves differently, left as it is because it is what is being
compared:

- When a model call raises, CrewAI runs the task again, up to twice more, with
  the same prompt. A transient provider error that fails a LangGraph run is
  retried here; a lasting one costs three attempts before the run fails.
- A reply it cannot parse as "Final Answer: ..." is taken as the final answer
  anyway. It does not ask again, so a plain JSON reply costs one call.

What CrewAI 1.6 needed to fit, found by running it rather than from its docs:

- It sends a request to an install tracker when it is imported, and anonymous
  telemetry when a crew runs. On its first run it also records every model call
  and asks on stdin, for 20 seconds, whether to upload the trace. The trace
  would include the documents and the company profile. All of it is switched
  off below. CrewAI reads the switches when it is first imported, so this
  module must be what imports it first; the agent's only route to CrewAI is
  through here. In 1.6, CREWAI_TESTING is the only switch for the first-run
  prompt. In that version it gates the prompt and the first-run collection,
  and nothing else.
- An `async_execution` task runs in a bare thread. Context variables are not
  copied, so the recorder loses its run. An exception there never reaches the
  task's future, so the crew waits forever. `_Task` fixes both.
- A sequential crew may not end on more than one async task. With n assessors,
  n-1 run at once and the last starts when they finish. LangGraph runs all n at
  once. That costs latency, and the measurement should show it, not hide it.
- A task's context defaults to every earlier task's output. Each task here gets
  `context=[]`, so no assessor reads another's verdict. The LangGraph assessors
  are independent, and these must be too.
- It writes outside the repository. Every task's description and output go to
  SQLite under the user data directory, for `crewai replay`; the description
  holds the company profile and the source text. CREWAI_STORAGE_DIR moves that
  file. It also creates a key for its own login store under
  `~/Library/Application Support/crewai` (`~/.local/share/crewai` on Linux).
- From 1.7 on, CrewAI pins `mcp` below 2. regwatch's MCP server needs 2.x, so
  the `crewai` extra holds CrewAI at 1.6.
"""

from __future__ import annotations

import contextvars
import os
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from typing import Any

#: Set before CrewAI is imported, and set rather than defaulted: a value left
#: over in the shell from another project must not ship regwatch's documents.
QUIET = {
    "CREWAI_DISABLE_TELEMETRY": "true",
    "CREWAI_TRACING_ENABLED": "false",
    "CREWAI_TESTING": "true",
}
os.environ.update(QUIET)

from crewai import Agent, Crew, Process, Task  # noqa: E402
from crewai.llms.base_llm import BaseLLM  # noqa: E402

from .llm import parse_json  # noqa: E402
from .specialists import REPLY_FORMAT, Specialist, finding  # noqa: E402

#: (step name, system prompt, user prompt, attempt) -> the model's reply text.
Complete = Callable[[str, str, str, int], str]

#: Claude's context window. CrewAI asks, to decide when to summarise history.
CONTEXT_WINDOW = 200_000


class PanelLLM(BaseLLM):
    """CrewAI's model interface over regwatch's. One per assessor per panel.

    It counts its own calls. An agent without tools answers in one, so a second
    call is CrewAI retrying the task, and it is recorded as attempt 2.
    """

    def __init__(self, *, model: str, step: str, complete: Complete) -> None:
        super().__init__(model=model, provider="regwatch")
        self.step = step
        self._complete = complete
        self.calls = 0

    def call(
        self,
        messages: str | list[dict[str, Any]],
        tools: Any = None,
        callbacks: Any = None,
        available_functions: Any = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: Any = None,
    ) -> str:
        self.calls += 1
        system, user = split_messages(messages)
        return self._complete(self.step, system, user, self.calls)

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        # The model interface takes no stop sequences, so CrewAI must not
        # rely on one cutting the reply short.
        return False

    def get_context_window_size(self) -> int:
        return CONTEXT_WINDOW


def split_messages(messages: str | list[dict[str, Any]]) -> tuple[str, str]:
    """CrewAI's chat messages as the (system, user) pair regwatch's model takes.

    An assessor's call is one system and one user message, passed through as
    they are. Should CrewAI ever send a longer conversation, the interface
    still takes one user message, so the turns are laid out in order.
    """
    if isinstance(messages, str):
        return "", messages
    system = "\n\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "system")
    turns = [m for m in messages if m.get("role") != "system"]
    if len(turns) == 1:
        return system, str(turns[0].get("content", ""))
    user = "\n\n".join(f"[{m.get('role', 'user')}]\n{m.get('content', '')}" for m in turns)
    return system, user


class _Task(Task):
    """A Task whose async run keeps the caller's context and reports failure.

    CrewAI 1.6 starts an async task in a bare thread. Context variables are not
    copied, so the recorder loses its run. An exception is never put on the
    future, so `kickoff` blocks forever. Both are fixed here, and nothing else
    about the task changes.
    """

    def execute_async(
        self,
        agent: Any = None,
        context: str | None = None,
        tools: Any = None,
    ) -> Future:
        future: Future = Future()

        def work() -> None:
            try:
                future.set_result(self._execute_core(agent, context, tools))
            except BaseException as exc:  # handed to whoever waits on the future
                future.set_exception(exc)

        ctx = contextvars.copy_context()
        threading.Thread(target=ctx.run, args=(work,), daemon=True).start()
        return future


def build_crew(
    specialists: Sequence[Specialist],
    message: str,
    *,
    model: str,
    complete: Complete,
) -> tuple[Crew, list[Task]]:
    """The panel as a crew: one agent and one task per specialist.

    `message` is the text a LangGraph assessor gets as its user prompt, and it
    is each task's description, word for word.
    """
    agents = [
        Agent(
            role=spec.role,
            goal=spec.goal,
            backstory=spec.backstory,
            llm=PanelLLM(model=model, step=f"assess:{spec.slug}", complete=complete),
            allow_delegation=False,
            verbose=False,
        )
        for spec in specialists
    ]
    last = len(agents) - 1
    tasks: list[Task] = [
        _Task(
            description=message,
            expected_output=f"JSON only: {REPLY_FORMAT}",
            agent=agent,
            # Independent assessors: no task reads another's answer.
            context=[],
            # As concurrent as a sequential crew allows. See the module notes.
            async_execution=i < last,
        )
        for i, agent in enumerate(agents)
    ]
    crew = Crew(
        agents=agents,
        tasks=tasks,
        process=Process.sequential,
        memory=False,
        planning=False,
        tracing=False,
        verbose=False,
    )
    return crew, tasks


def run_panel(
    specialists: Sequence[Specialist],
    message: str,
    *,
    model: str,
    complete: Complete,
) -> list[dict[str, Any]]:
    """Run the crew. Return one finding per specialist, in the order given."""
    if not specialists:
        return []
    crew, tasks = build_crew(specialists, message, model=model, complete=complete)
    crew.kickoff()
    return [
        finding(spec.slug, parse_json(task.output.raw if task.output else ""))
        for spec, task in zip(specialists, tasks, strict=True)
    ]
