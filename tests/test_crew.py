"""The specialist panel as a CrewAI crew, inside the same graph.

Skipped unless the `crewai` extra is installed (make install-crewai): the core
install and CI do not need CrewAI. Driven by a fake model like every other
agent test, so there is no API key, no network and no cost.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import threading
from collections import Counter
from datetime import date
from pathlib import Path

import pytest

# regwatch's crew module, not CrewAI itself: the module switches off CrewAI's
# telemetry before importing it, and CrewAI acts on those switches the moment
# it is first imported. importorskip("crewai") would import it with them unset.
pytest.importorskip(
    "regwatch.agent.crew",
    reason="needs the crewai extra: make install-crewai",
    exc_type=ModuleNotFoundError,
)

from regwatch.agent.crew import QUIET, run_panel, split_messages  # noqa: E402
from regwatch.agent.graph import AgentConfig, build_agent, outcome  # noqa: E402
from regwatch.agent.llm import Budget, LLMReply  # noqa: E402
from regwatch.agent.specialists import GENERALIST, SPECIALISTS, aggregate  # noqa: E402
from regwatch.sources.base import DocumentRef, FetchedDocument, RawStore  # noqa: E402
from regwatch.telemetry import MemorySink, Recorder, Status  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

COMPANY = {"sector": "software", "size": "sme", "country": "ES", "uses_ai": True}

DOC = {
    "document_id": "32026D2611",
    "title": "Decision on artificial intelligence systems and personal data",
    "published": "2026-11-26",
    "text": "Article 1\nProviders of AI systems shall keep technical documentation.",
}

FINDING_KEYS = {"specialist", "relevant", "why", "confidence", "in_scope"}

#: A panel that disagrees with itself, so the aggregator has work to do.
VERDICTS = {
    "data-protection": {"relevant": False, "why": "VERDICT-dp", "confidence": "high"},
    "ai-act": {"relevant": True, "why": "VERDICT-ai", "confidence": "high"},
    "cybersecurity": {"relevant": False, "why": "VERDICT-cy", "in_scope": False},
    "employment": {"relevant": False, "why": "VERDICT-em", "confidence": "medium"},
    "immigration": {"relevant": True, "why": "VERDICT-im", "confidence": "low"},
}


def j(**kw) -> str:
    return json.dumps(kw)


def asking(system: str):
    """Which assessor a prompt belongs to, in either panel: both carry its scope."""
    for spec in [*SPECIALISTS.values(), GENERALIST]:
        if spec.scope in system:
            return spec
    return None


class PanelModel:
    """A fake model that answers by who is asking, not in call order.

    The crew's assessors run concurrently, so the order they call in is not
    fixed. `fail` makes an assessor's first n calls raise, as a provider would.
    """

    model = "mock"

    def __init__(self, verdicts=VERDICTS, *, fail: dict[str, int] | None = None):
        self.verdicts = verdicts
        self.fail = dict(fail or {})
        self.prompts: list[tuple[str, str]] = []
        self._lock = threading.Lock()

    def complete(self, system: str, user: str, *, max_tokens: int = 1024) -> LLMReply:
        with self._lock:
            self.prompts.append((system, user))
            spec = asking(system)
            if spec is not None and self.fail.get(spec.slug, 0) > 0:
                self.fail[spec.slug] -= 1
                raise RuntimeError(f"provider unavailable for {spec.slug}")
        if system.startswith("You screen"):
            text = j(maybe_relevant=True, why="mentions AI")
        elif spec is None:
            text = j(brief="Providers must keep documentation [32026D2611].", citations=[DOC_ID])
        else:
            text = j(**{"in_scope": True, **self.verdicts.get(spec.slug, {"relevant": False})})
        return LLMReply(text=text, model=self.model, tokens_in=1000, tokens_out=120)

    def assessor_prompts(self, slug: str) -> list[tuple[str, str]]:
        return [(s, u) for s, u in self.prompts if (a := asking(s)) and a.slug == slug]


DOC_ID = DOC["document_id"]


@pytest.fixture(autouse=True)
def crewai_writes_into_the_test_directory(tmp_path, monkeypatch):
    """CrewAI 1.6 writes a task log and a login key under the home directory.
    Point it at the test's own directory, not the developer's home."""
    monkeypatch.setenv("HOME", str(tmp_path))


def run(config: AgentConfig, model: PanelModel | None = None, *, thread: str = "t"):
    model = model or PanelModel()
    sink = MemorySink()
    agent = build_agent(llm=model, recorder=Recorder(sink), config=config)
    state = agent.run(DOC, COMPANY, thread_id=thread)
    return state, sink.runs[0], model


# ------------------------------------------------------------- the panel itself


def test_the_crew_yields_the_findings_the_aggregator_reads():
    panel = [SPECIALISTS["data-protection"], SPECIALISTS["ai-act"], SPECIALISTS["immigration"]]
    model = PanelModel()

    def complete(step: str, system: str, user: str, attempt: int) -> str:
        return model.complete(system, user).text

    findings = run_panel(panel, "Company: {}\n\nDocument: X", model="mock", complete=complete)

    assert [f["specialist"] for f in findings] == ["data-protection", "ai-act", "immigration"]
    assert all(set(f) == FINDING_KEYS for f in findings)
    assert findings[1] == {
        "specialist": "ai-act",
        "relevant": True,
        "why": "VERDICT-ai",
        "confidence": "high",
        "in_scope": True,
    }
    verdict = aggregate(findings)
    assert verdict.relevant is True
    assert verdict.votes_for == ["ai-act", "immigration"]
    assert verdict.votes_against == ["data-protection"]


def test_both_panels_reach_the_same_verdict_on_the_same_answers():
    """Same router, same aggregator, same answers: the frameworks must agree.
    Anything else would make a comparison of them a comparison of bugs."""
    config = dict(route_all=True, triage_model="mock", draft_model="mock")
    lg, lg_run, _ = run(AgentConfig(crew="langgraph", **config), thread="lg")
    cr, cr_run, _ = run(AgentConfig(crew="crewai", **config), thread="cr")

    def by_slug(state):
        return sorted(state["findings"], key=lambda f: f["specialist"])

    assert by_slug(cr) == by_slug(lg)
    assert len(cr["findings"]) == len(SPECIALISTS)
    assert cr["verdict"] == lg["verdict"]
    assert outcome(cr) == outcome(lg) == "awaiting_approval"
    assert cr["brief"] == lg["brief"]

    def steps(r):
        return Counter(s.name for s in r.steps)

    assert steps(cr_run) == steps(lg_run), "one recorded call per assessor in either panel"
    assert (lg_run.meta["crew"], cr_run.meta["crew"]) == ("langgraph", "crewai")


def test_each_assessor_is_asked_the_same_question_in_either_panel():
    _, _, lg = run(AgentConfig(crew="langgraph", route_all=True), thread="q1")
    _, _, cr = run(AgentConfig(crew="crewai", route_all=True), thread="q2")
    for slug, spec in SPECIALISTS.items():
        [(lg_system, lg_user)] = lg.assessor_prompts(slug)
        [(cr_system, cr_user)] = cr.assessor_prompts(slug)
        # The company, the document and the delimited sources, word for word.
        assert lg_user in cr_user
        # The brief is spread over role, backstory and goal, but all of it is there.
        assert f"You are {spec.role}." in cr_system
        for part in (spec.scope, spec.backstory):
            assert part in cr_system and part in lg_system


def test_no_assessor_reads_another_assessors_answer():
    """CrewAI hands each task every earlier task's output unless told not to.
    The LangGraph assessors are independent; these must be too."""
    _, _, model = run(AgentConfig(crew="crewai", route_all=True))
    for slug in SPECIALISTS:
        [(system, user)] = model.assessor_prompts(slug)
        prompt = system + user
        assert "VERDICT-" not in prompt, f"{slug} saw another assessor's verdict"


def test_the_crewai_graph_runs_the_panel_in_one_node():
    default = set(build_agent(llm=PanelModel()).get_graph().nodes)
    crew = set(build_agent(llm=PanelModel(), config=AgentConfig(crew="crewai")).get_graph().nodes)
    assert "panel" in crew and "specialist" not in crew
    assert crew - {"panel"} == default - {"specialist"}, "everything else is the same graph"


def test_single_mode_puts_one_generalist_on_the_crew():
    state, r, _ = run(AgentConfig(crew="crewai", mode="single"))
    assert [f["specialist"] for f in state["findings"]] == ["generalist"]
    assert [s.name for s in r.steps if s.name.startswith("assess:")] == ["assess:generalist"]


# ----------------------------------------------------------- what CrewAI adds


def test_every_crew_call_is_recorded_on_the_run_with_its_tokens():
    """Async tasks run in their own threads; the recorder must still find the run."""
    _, r, _ = run(AgentConfig(crew="crewai", route_all=True))
    assessors = [s for s in r.steps if s.name.startswith("assess:")]
    assert {s.name for s in assessors} == {f"assess:{slug}" for slug in SPECIALISTS}
    assert all(s.status is Status.OK and s.tokens_in == 1000 for s in assessors)
    assert all(s.model == "mock" and s.attempt == 1 for s in assessors)
    assert r.retries == 0


def test_a_traced_crew_puts_every_call_and_retry_under_the_panel(langsmith_capture):
    """LangSmith sees the crew as one panel node, each assessor's call a span
    under it, CrewAI's own retry included; tagged with the panel, and with the
    same tokens as the run record."""
    from regwatch.agent.tracing import reconcile

    trace, session = langsmith_capture
    sink = MemorySink()
    config = AgentConfig(crew="crewai", route_all=True)
    agent = build_agent(
        llm=PanelModel(fail={"ai-act": 1}), recorder=Recorder(sink), config=config, tracing=trace
    )
    agent.run(DOC, COMPANY, thread_id="t", variant="crewai")
    trace.flush()

    runs = session.runs().values()
    [panel] = [r for r in runs if r["name"] == "panel"]
    spans = [r for r in runs if r["name"].startswith("assess:")]
    assert {s["parent_run_id"] for s in spans} == {panel["id"]}
    assert sorted(s["name"] for s in spans) == sorted(
        [f"assess:{slug}" for slug in SPECIALISTS] + ["assess:ai-act"]
    )
    [root] = [r for r in runs if r["name"] == "regwatch"]
    assert {"variant:crewai", "panel:crewai"} <= set(root["tags"])
    usage = [
        ((s.get("extra") or {}).get("metadata") or {}).get("usage_metadata") or {} for s in spans
    ]
    traced = [
        {
            "name": s["name"],
            **{k: u.get(k) for k in ("input_tokens", "output_tokens", "total_cost")},
        }
        for s, u in zip(spans, usage, strict=True)
    ]
    assessors = {
        "steps": [st for st in sink.runs[0].to_dict()["steps"] if st["name"].startswith("assess:")]
    }
    assert reconcile(assessors, traced).agrees
    assert "VERDICT-" not in session.bodies()


def test_a_failed_call_is_retried_by_crewai_and_the_retry_is_counted():
    """CrewAI runs a failed task again on its own. LangGraph does not, so the
    difference has to show in the trace rather than vanish into a success."""
    model = PanelModel(fail={"ai-act": 1})
    state, r, _ = run(AgentConfig(crew="crewai"), model)
    assert outcome(state) == "awaiting_approval"
    ai = [(s.attempt, s.status) for s in r.steps if s.name == "assess:ai-act"]
    assert ai == [(1, Status.FAILED), (2, Status.OK)]
    assert r.retries == 1


def test_a_lasting_failure_reaches_the_caller_instead_of_hanging_the_crew():
    """CrewAI 1.6 never puts an async task's exception on its future, so an
    unpatched crew waits forever. The panel must fail, and fail promptly."""
    model = PanelModel(fail={"data-protection": 99})
    agent = build_agent(llm=model, config=AgentConfig(crew="crewai", route_all=True))
    raised: list[BaseException] = []

    def go():
        try:
            agent.run(DOC, COMPANY, thread_id="hang")
        except BaseException as exc:
            raised.append(exc)

    worker = threading.Thread(target=go, daemon=True)
    worker.start()
    worker.join(timeout=60)
    assert not worker.is_alive(), "the crew hung on a failed async task"
    assert raised and isinstance(raised[0], RuntimeError)
    assert "provider unavailable" in str(raised[0])


def test_the_budget_stops_a_crew_run():
    state, _, _ = run(AgentConfig(crew="crewai", route_all=True, budget=Budget(max_calls=3)))
    assert state["status"] == "budget_exceeded"
    assert outcome(state) == "budget_exceeded"


#: Run in a fresh interpreter: every lookup and connection is refused and
#: recorded from the first line, before anything imports CrewAI.
_GUARDED = """
import json, socket, sys, time
attempts = []
def refuse(*args, **kwargs):
    attempts.append(repr(args[1:] or args)[:120])
    raise OSError("network blocked")
socket.socket.connect = refuse
socket.getaddrinfo = refuse
{body}
time.sleep(1.5)  # a background sender gets its chance to try
print(json.dumps(attempts))
"""


def _attempts(body: str, home: Path) -> list[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CREWAI_", "OTEL_"))}
    env.update(HOME=str(home), PYTHONPATH=str(ROOT / "src"))
    script = textwrap.dedent(_GUARDED).format(body=textwrap.dedent(body))
    done = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        cwd=home,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_the_crew_sends_nothing_over_the_network(tmp_path):
    """CrewAI 1.6 pings an install tracker on import, sends telemetry when a
    crew runs, and offers to upload a trace. Through regwatch, none of it."""
    # The control: imported bare, CrewAI tries to phone home, and the guard
    # sees it. Without this, an empty list below could mean a blind guard.
    assert _attempts("import crewai", tmp_path), "the guard caught nothing; it proves nothing"

    body = """
    import json
    from regwatch.agent.crew import run_panel
    from regwatch.agent.specialists import SPECIALISTS
    reply = json.dumps({"relevant": True, "why": "w", "confidence": "high", "in_scope": True})
    found = run_panel(
        list(SPECIALISTS.values())[:3], "Document: X", model="mock",
        complete=lambda step, system, user, attempt: reply,
    )
    assert [f["relevant"] for f in found] == [True, True, True], found
    """
    assert _attempts(body, tmp_path) == []
    assert all(os.environ[k] == v for k, v in QUIET.items())


def test_split_messages_passes_one_turn_through_and_lays_out_more():
    assert split_messages("hello") == ("", "hello")
    one = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    assert split_messages(one) == ("S", "U")
    more = [*one, {"role": "assistant", "content": "A"}, {"role": "user", "content": "V"}]
    system, user = split_messages(more)
    assert system == "S"
    assert user == "[user]\nU\n\n[assistant]\nA\n\n[user]\nV"


# ----------------------------------------------------------- the command line


def _run_agent_module():
    spec = importlib.util.spec_from_file_location("run_agent", ROOT / "scripts" / "run_agent.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_agent_runs_end_to_end_with_the_crew_on_the_mock_model(tmp_path, capsys):
    raw = RawStore(tmp_path / "raw")
    ref = DocumentRef(
        "eur-lex", DOC_ID, DOC["title"], date(2026, 11, 26), "eng", "https://example.invalid"
    )
    raw.put(
        FetchedDocument(ref, b"<html><body><p>Article 1</p><p>AI.</p></body></html>", "text/html")
    )
    runs, decisions = tmp_path / "runs.jsonl", tmp_path / "decisions.jsonl"

    code = _run_agent_module().main(
        [
            "--mock",
            "--crew",
            "crewai",
            "--local",
            "--raw",
            str(tmp_path / "raw"),
            "--approvals",
            str(tmp_path / "approvals"),
            "--runs",
            str(runs),
            "--decisions",
            str(decisions),
        ]
    )

    assert code == 0
    assert "Specialist panel: crewai" in capsys.readouterr().out
    [decision] = [json.loads(line) for line in decisions.read_text().splitlines()]
    assert decision["crew"] == "crewai"
    assert decision["findings"] and all(set(f) == FINDING_KEYS for f in decision["findings"])
    assert decision["verdict"]["policy"] == "any"
    [trace] = [json.loads(line) for line in runs.read_text().splitlines()]
    assert trace["meta"]["crew"] == "crewai"
    assert any(s["name"].startswith("assess:") for s in trace["steps"])
