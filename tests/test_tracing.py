"""LangSmith tracing: off unless asked for, and redacted when on.

Nothing here reaches the network. The traced tests hand the real LangSmith
client a session that records each request instead of sending it, so what they
check is the bytes that would have left, after the SDK and the redaction have
done their work.
"""

from __future__ import annotations

import importlib.util
import json
from datetime import date
from pathlib import Path
from typing import Any

import langsmith
import pytest
import requests

from conftest import FAKE_KEY
from regwatch.agent import tracing
from regwatch.agent.graph import AgentConfig, build_agent, variant_name
from regwatch.agent.llm import LLMReply, ScriptedLLM
from regwatch.agent.tracing import (
    DEFAULT_KEY_PARAMETER,
    DEFAULT_PROJECT,
    ENDPOINT_ENV,
    KEY_ENV,
    KEY_PARAM_ENV,
    PROJECT_ENV,
    SWITCH,
    Tracing,
    TracingKeyError,
    reconcile,
    redact,
    redact_error,
    redact_metadata,
    usage_metadata,
)
from regwatch.corpus import Corpus
from regwatch.evals.real_agent import GraphAgent, variant_config
from regwatch.profiles import company_view, load_profile
from regwatch.sources.base import DocumentRef, FetchedDocument, RawStore
from regwatch.telemetry import Recorder

ROOT = Path(__file__).resolve().parents[1]

MODEL = "claude-haiku-4-5"

# Text that must never leave: the source, the model's words, the title.
SOURCE = "SOURCE-SENTINEL Providers shall register under Article 5."
WHY = "WHY-SENTINEL the company is a provider."
BRIEF = "BRIEF-SENTINEL Providers must register [32026R2593]."
TITLE = "TITLE-SENTINEL Regulation on AI providers, data protection and cybersecurity"
HEADING = "BOE-A-2026-25445 Primero.\u2003Aprobación del Acuerdo de la Comisión Mixta."


class StubSSM:
    def __init__(self, value: str | None = None):
        self.value = value
        self.asked: list[tuple[str, bool]] = []

    def get_parameter(self, *, Name: str, WithDecryption: bool) -> dict:  # noqa: N803 - boto3's names
        self.asked.append((Name, WithDecryption))
        if self.value is None:
            raise AssertionError("SSM was read")
        return {"Parameter": {"Name": Name, "Value": self.value}}


@pytest.fixture
def captured(langsmith_capture):
    return langsmith_capture


def lexflow() -> dict[str, Any]:
    return company_view(load_profile(ROOT / "evals" / "profiles" / "lexflow-ai.json"))


def answers(model: str = MODEL) -> ScriptedLLM:
    """Every step says yes, so a run reaches the approval pause."""
    return ScriptedLLM(
        model=model,
        default=json.dumps(
            {
                "maybe_relevant": True,
                "relevant": True,
                "in_scope": True,
                "confidence": "high",
                "why": WHY,
                "brief": BRIEF,
                "citations": ["32026R2593"],
            }
        ),
    )


DOCUMENT = {
    "document_id": "32026R2593",
    "title": TITLE,
    "published": "2026-11-26",
    "text": SOURCE,
}


def run_traced(trace: Tracing, *, variant: str = "route_all", **cfg: Any):
    rec = Recorder()
    config = AgentConfig(triage_model=MODEL, draft_model=MODEL, route_all=True, **cfg)
    agent = build_agent(llm=answers(), recorder=rec, config=config, tracing=trace)
    state = agent.run(DOCUMENT, lexflow(), thread_id="32026R2593-lexflow-ai", variant=variant)
    trace.flush()
    return state, rec.last_run


def strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in strings(v)]
    return []


# ------------------------------------------------------------ the switch


def test_off_without_the_switch_and_no_key_is_read():
    ssm = StubSSM()
    assert not Tracing.from_env({}, ssm=ssm).enabled
    assert not Tracing.from_env({KEY_ENV: FAKE_KEY}, ssm=ssm).enabled
    assert ssm.asked == []


@pytest.mark.parametrize("value", ["", "false", "0", "1", "yes"])
def test_only_true_turns_it_on(value, clients):
    assert not Tracing.from_env({SWITCH: value, KEY_ENV: FAKE_KEY}).enabled


def test_the_sdks_other_switches_do_not_turn_it_on(clients):
    """regwatch reads LANGSMITH_TRACING only. The legacy names are what a shell
    keeps from another project."""
    env = {"LANGCHAIN_TRACING_V2": "true", "LANGSMITH_TRACING_V2": "true", KEY_ENV: FAKE_KEY}
    assert not Tracing.from_env(env, ssm=StubSSM()).enabled


@pytest.fixture
def clients(monkeypatch) -> list[dict[str, Any]]:
    """The clients `from_env` builds, recorded instead of made: a real one
    starts a background thread that calls the LangSmith API."""
    made: list[dict[str, Any]] = []

    def make(api_key: str, **options: Any) -> dict[str, Any]:
        made.append({"api_key": api_key, **options})
        return made[-1]

    monkeypatch.setattr(tracing, "make_client", make)
    return made


def test_on_with_a_key_in_the_environment(clients):
    env = {
        SWITCH: "True",
        KEY_ENV: FAKE_KEY,
        PROJECT_ENV: "regwatch-dev",
        ENDPOINT_ENV: "https://eu.api.smith.langchain.com",
    }
    trace = Tracing.from_env(env, ssm=StubSSM())
    assert trace.enabled
    assert trace.project == "regwatch-dev"
    assert clients == [{"api_key": FAKE_KEY, "api_url": "https://eu.api.smith.langchain.com"}]
    default = Tracing.from_env({SWITCH: "true", KEY_ENV: FAKE_KEY})
    assert (default.project, clients[-1]["api_url"]) == (DEFAULT_PROJECT, None)


def test_without_a_key_in_the_environment_it_is_read_from_ssm(clients):
    ssm = StubSSM(FAKE_KEY)
    assert Tracing.from_env({SWITCH: "true"}, ssm=ssm).enabled
    assert ssm.asked == [(DEFAULT_KEY_PARAMETER, True)]
    assert clients[0]["api_key"] == FAKE_KEY

    other = StubSSM(FAKE_KEY)
    Tracing.from_env({SWITCH: "true", KEY_PARAM_ENV: "/elsewhere/key"}, ssm=other)
    assert other.asked == [("/elsewhere/key", True)]


def test_a_key_read_from_ssm_stays_out_of_the_environment(clients):
    import os

    Tracing.from_env({SWITCH: "true"}, ssm=StubSSM(FAKE_KEY))
    assert FAKE_KEY not in os.environ.values()


@pytest.mark.parametrize(
    "value",
    [
        "",
        "lsv2_...",
        "PLACEHOLDER-SET-ME-WITH-THE-CLI",
        "lsv2_pt_short",
        # The Anthropic key in the wrong parameter.
        "sk-ant-api03-" + "x" * 80,
    ],
)
def test_a_switch_on_with_no_real_key_stops_and_never_echoes_it(value, clients):
    with pytest.raises(TracingKeyError) as err:
        Tracing.from_env({SWITCH: "true"}, ssm=StubSSM(value))
    if value:
        assert value not in str(err.value)
    assert "SSM parameter" in str(err.value)
    assert clients == []


# --------------------------------------------------------------- redaction


def test_ids_verdicts_and_counts_leave_and_text_does_not():
    state = {
        "document": {"document_id": "32026R2593", "title": TITLE, "published": "2026-11-26"},
        "context": [
            {"doc_id": "BOE-A-2026-25445", "citation": HEADING, "score": 3.5, "text": SOURCE}
        ],
        "findings": [
            {
                "specialist": "ai-act",
                "relevant": True,
                "confidence": "high",
                "in_scope": True,
                "why": WHY,
            }
        ],
        "brief": BRIEF,
        "citations": ["32026R2593"],
        "repairs": 0,
        "error": None,
    }
    out = redact(state)
    assert out["document"] == {
        "document_id": "32026R2593",
        "title": f"[redacted: {len(TITLE)} chars]",
        "published": "2026-11-26",
    }
    # A BOE chunk's citation carries the section's heading: document text.
    assert out["context"] == [
        {
            "doc_id": "BOE-A-2026-25445",
            "citation": f"[redacted: {len(HEADING)} chars]",
            "score": 3.5,
            "text": f"[redacted: {len(SOURCE)} chars]",
        }
    ]
    assert out["findings"][0]["specialist"] == "ai-act"
    assert out["findings"][0]["why"] == f"[redacted: {len(WHY)} chars]"
    assert out["brief"] == f"[redacted: {len(BRIEF)} chars]"
    assert out["citations"] == ["32026R2593"]
    assert (out["repairs"], out["error"]) == (0, None)


def test_the_company_is_never_walked_into():
    """Even its fields that share a name with a kept key."""
    company = {"relevant": True, "status": "pre-launch", "country": "ES"}
    assert redact({"company": company}) == {"company": "[redacted: 3 keys]"}
    assert "pre-launch" not in json.dumps(redact({"company": lexflow()}))


def test_numbers_under_unknown_keys_and_long_text_under_kept_ones_are_redacted():
    assert redact({"employees": 12}) == {"employees": "[redacted: number]"}
    assert redact({"document_id": "x" * 81}) == {"document_id": "[redacted: 81 chars]"}


def test_an_object_it_does_not_know_is_replaced_by_its_type():
    """LangGraph's Send carries the company and the sources to each specialist."""
    from langgraph.types import Send

    sends = [Send("specialist", {"company": lexflow(), "context": [{"text": SOURCE}]})]
    assert redact({"output": sends}) == {"output": ["[redacted: Send]"]}


def test_metadata_keeps_structure_and_usage_and_drops_the_rest():
    meta = {
        "thread_id": "32026R2593-lexflow-ai",
        "LANGSMITH_PROJECT": "regwatch",
        "langgraph_node": "specialist",
        "ls_model_name": MODEL,
        "usage_metadata": {"input_tokens": 1},
        "variant": "single",
        "panel": "crewai",
        "anything_else": "x",
    }
    assert set(redact_metadata(meta)) == {
        "langgraph_node",
        "ls_model_name",
        "usage_metadata",
        "variant",
        "panel",
    }


def test_an_error_leaves_as_its_type_only():
    error = "GraphInterrupt((Interrupt(value={'brief': 'secret'}),))\n\nTraceback (most recent)..."
    assert redact_error(error) == f"GraphInterrupt [message redacted: {len(error)} chars]"
    assert redact_error(None) is None


def test_usage_counts_cache_tokens_as_input_as_langsmith_does():
    usage = usage_metadata(
        tokens_in=100,
        tokens_out=10,
        cache_read_tokens=50,
        cache_write_tokens=20,
        input_cost=0.25,
        output_cost=0.5,
    )
    assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (170, 10, 180)
    assert usage["input_token_details"] == {"cache_read": 50, "cache_creation": 20}
    assert usage["total_cost"] == 0.75


# --------------------------------------------------- what a traced run sends


def test_what_leaves_is_shape_not_content(captured):
    trace, session = captured
    run_traced(trace)
    sent = session.bodies()

    assert len(session.runs()) > 10
    assert "[redacted:" in sent
    for secret in [SOURCE, WHY, BRIEF, TITLE, "SENTINEL", FAKE_KEY]:
        assert secret not in sent
    # Every piece of the company profile long enough to mean something.
    leaked = [s for s in strings(lexflow()) if len(s) >= 8 and s in sent]
    assert leaked == []
    # The thread id names the company.
    assert "lexflow" not in sent


BOE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<documento>
  <metadatos><identificador>BOE-A-2026-25445</identificador></metadatos>
  <texto>
    <p class="parrafo">El traspaso de funciones de autorización de trabajo se acuerda.</p>
    <p class="articulo">Primero.\u2003HEADING-SENTINEL Aprobación del acuerdo.</p>
    <p class="parrafo">Se aprueba el traspaso de funciones de autorización de trabajo.</p>
  </texto>
</documento>"""


def test_a_retrieved_section_heading_does_not_leave(captured, tmp_path):
    """A BOE chunk's citation carries its section's heading, which is the
    document's own text. Found in what LangSmith stored from the first real
    traced run, 2026-12-12: the mock runs before it had EUR-Lex citations,
    which are only an id and an article number."""
    trace, session = captured
    store = RawStore(tmp_path)
    title = "Traspaso de funciones de autorización de trabajo"
    ref = DocumentRef("boe", "BOE-A-2026-25445", title, date(2026, 12, 2), "spa", "u")
    store.put(FetchedDocument(ref, BOE_XML.encode(), "application/xml"))
    config = AgentConfig(triage_model=MODEL, draft_model=MODEL)
    agent = build_agent(llm=answers(), corpus=Corpus(store=store), config=config, tracing=trace)
    document = {"document_id": ref.doc_id, "title": title, "published": "2026-12-02"}
    state = agent.run(document, lexflow(), thread_id="t", variant="specialists")
    trace.flush()

    # The graph had the heading; LangSmith did not get it.
    assert any("HEADING-SENTINEL" in c["citation"] for c in state["context"])
    assert "HEADING-SENTINEL" not in session.bodies()


def test_the_fan_out_is_one_trace_with_an_llm_span_per_specialist(captured):
    trace, session = captured
    _, run = run_traced(trace)
    runs = session.runs()
    by_name: dict[str, list[dict]] = {}
    for r in runs.values():
        by_name.setdefault(r["name"], []).append(r)

    [root] = by_name["regwatch"]
    assert run.meta["trace_id"] == root["id"]
    assert {r["trace_id"] for r in runs.values()} == {root["id"]}
    [graph] = by_name["LangGraph"]
    assert graph["parent_run_id"] == root["id"]

    branches = by_name["specialist"]
    assert len(branches) == 5
    assert all(b["parent_run_id"] == graph["id"] for b in branches)
    spans = [r for r in runs.values() if r["name"].startswith("assess:")]
    assert {s["parent_run_id"] for s in spans} == {b["id"] for b in branches}
    assert all(s["run_type"] == "llm" for s in spans)


def test_each_llm_span_carries_the_run_records_tokens_and_cost(captured):
    trace, session = captured
    _, run = run_traced(trace)
    spans = [r for r in session.runs().values() if r["run_type"] == "llm"]
    traced = [
        {
            "name": s["name"],
            "input_tokens": s["extra"]["metadata"]["usage_metadata"]["input_tokens"],
            "output_tokens": s["extra"]["metadata"]["usage_metadata"]["output_tokens"],
            "total_cost": s["extra"]["metadata"]["usage_metadata"]["total_cost"],
        }
        for s in spans
    ]
    result = reconcile(run.to_dict(), traced)
    assert result.agrees, result.disagreements()
    assert result.total("traced").cost_usd == pytest.approx(run.cost_usd)
    assert result.total("traced").cost_usd > 0
    meta = spans[0]["extra"]["metadata"]
    assert (meta["ls_provider"], meta["ls_model_name"]) == ("anthropic", MODEL)


def test_runs_are_tagged_with_the_variant_and_the_panel(captured):
    trace, session = captured
    run_traced(trace, variant="route_all")
    [root] = [r for r in session.runs().values() if r["name"] == "regwatch"]
    assert {"variant:route_all", "panel:langgraph"} <= set(root["tags"])
    meta = root["extra"]["metadata"]
    assert (meta["variant"], meta["panel"], meta["document_id"]) == (
        "route_all",
        "langgraph",
        "32026R2593",
    )


def test_the_approval_pause_does_not_ship_the_brief_in_its_error(captured):
    trace, session = captured
    run_traced(trace)
    [approval] = [r for r in session.runs().values() if r["name"] == "approval"]
    assert approval["error"].startswith("GraphInterrupt [message redacted:")


class SeesTracing(ScriptedLLM):
    """Notes, at each call, whether LangSmith would trace it."""

    def complete(self, system: str, user: str, *, max_tokens: int = 1024) -> LLMReply:
        self.seen = [*getattr(self, "seen", []), langsmith.utils.tracing_is_enabled()]
        return super().complete(system, user, max_tokens=max_tokens)


def test_off_means_off_even_with_the_sdks_switch_in_the_environment(monkeypatch):
    """LangGraph would trace by itself, unredacted, on the SDK's switch."""
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.setenv(name, "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", FAKE_KEY)
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "https://langsmith.invalid")
    sent: list[str] = []
    monkeypatch.setattr(requests.Session, "request", lambda self, m, url, *a, **k: sent.append(url))
    langsmith.utils.get_env_var.cache_clear()
    try:
        assert langsmith.utils.tracing_is_enabled()  # the SDK alone would trace
        llm = SeesTracing(model=MODEL, default=answers().default)
        agent = build_agent(llm=llm, config=AgentConfig(triage_model=MODEL, draft_model=MODEL))
        agent.run(DOCUMENT, lexflow(), thread_id="t")
        from langchain_core.tracers.langchain import wait_for_all_tracers

        wait_for_all_tracers()
    finally:
        langsmith.utils.get_env_var.cache_clear()
    assert llm.seen and not any(llm.seen)
    assert sent == []


def test_the_eval_harness_tags_each_variant(captured):
    trace, session = captured
    rec = Recorder()
    agent = GraphAgent(
        llm=answers(),
        config=variant_config("single", model=MODEL),
        variant="single",
        tracing=trace,
    )
    with rec.run("32026R2593", variant="single"):
        agent({**DOCUMENT, "company": lexflow()}, rec)
    trace.flush()
    [root] = [r for r in session.runs().values() if r["name"] == "regwatch"]
    assert {"variant:single", "panel:langgraph"} <= set(root["tags"])
    assert rec.last_run.meta["trace_id"] == root["id"]


# ------------------------------------------------------------ reconciliation


def _step(name: str, tin: int, tout: int, cost: float, **kw: Any) -> dict:
    return {
        "name": name,
        "kind": "llm",
        "tokens_in": tin,
        "tokens_out": tout,
        "cost_usd": cost,
        **kw,
    }


def test_reconcile_agrees_step_by_step():
    local = {
        "steps": [
            _step("triage", 100, 10, 0.00015),
            _step("assess:ai-act", 200, 20, 0.0003, cache_read_tokens=50),
            {"name": "retrieve", "kind": "retrieval"},
        ]
    }
    traced = [
        {"name": "triage", "input_tokens": 100, "output_tokens": 10, "total_cost": 0.00015},
        {"name": "assess:ai-act", "input_tokens": 250, "output_tokens": 20, "total_cost": 0.0003},
    ]
    result = reconcile(local, traced)
    assert result.agrees
    assert result.steps == ["assess:ai-act", "triage"]
    assert result.total("local").input_tokens == 350


def test_reconcile_names_the_steps_that_disagree():
    local = {"steps": [_step("triage", 100, 10, 0.1), _step("draft", 300, 30, 0.2)]}
    traced = [
        {"name": "triage", "input_tokens": 100, "output_tokens": 10, "total_cost": 0.1},
        {"name": "draft", "input_tokens": 300, "output_tokens": 30, "total_cost": 0.25},
        {"name": "critic", "input_tokens": 1, "output_tokens": 1, "total_cost": None},
    ]
    assert reconcile(local, traced).disagreements() == ["critic", "draft"]


def test_a_failed_call_counts_on_both_sides():
    local = {"steps": [_step("triage", 0, 0, 0.0, status="failed")]}
    traced = [{"name": "triage", "input_tokens": None, "output_tokens": None, "total_cost": None}]
    assert reconcile(local, traced).agrees


# ------------------------------------------------------------ the scripts


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_command_line_names_the_variant():
    mod = _script("run_agent")
    for argv, variant in [
        ([], "specialists"),
        (["--single"], "single"),
        (["--route-all"], "route_all"),
    ]:
        assert variant_name(mod.agent_config(mod.parser().parse_args(argv), "m")) == variant
    with pytest.raises(SystemExit):
        mod.parser().parse_args(["--single", "--route-all"])


def _store(tmp_path) -> Path:
    raw = RawStore(tmp_path / "raw")
    ref = DocumentRef("eur-lex", "32026R2593", TITLE, date(2026, 11, 26), "eng", "u")
    raw.put(
        FetchedDocument(ref, b"<html><body><p>Article 5</p><p>AI.</p></body></html>", "text/html")
    )
    return tmp_path / "raw"


def _argv(tmp_path, *extra: str) -> list[str]:
    return [
        "--mock",
        "--local",
        "--raw",
        str(_store(tmp_path)),
        "--approvals",
        str(tmp_path / "approvals"),
        "--runs",
        str(tmp_path / "runs.jsonl"),
        "--decisions",
        str(tmp_path / "decisions.jsonl"),
        *extra,
    ]


def test_run_agent_without_the_switch_runs_untraced(tmp_path, capsys):
    assert _script("run_agent").main(_argv(tmp_path)) == 0
    assert "LangSmith tracing: off" in capsys.readouterr().out
    [run] = [json.loads(line) for line in (tmp_path / "runs.jsonl").read_text().splitlines()]
    assert run["variant"] == "specialists"
    assert "trace_id" not in run["meta"]


def test_run_agent_with_the_switch_traces_each_document(tmp_path, monkeypatch, captured, capsys):
    trace, session = captured
    monkeypatch.setenv(SWITCH, "true")
    monkeypatch.setenv(KEY_ENV, FAKE_KEY)
    monkeypatch.setattr(tracing, "make_client", lambda key, **_: trace.client)

    assert _script("run_agent").main(_argv(tmp_path, "--route-all")) == 0
    assert "LangSmith tracing: on" in capsys.readouterr().out
    [run] = [json.loads(line) for line in (tmp_path / "runs.jsonl").read_text().splitlines()]
    [root] = [r for r in session.runs().values() if r["name"] == "regwatch"]
    assert run["meta"]["trace_id"] == root["id"]
    assert {"variant:route_all", "panel:langgraph"} <= set(root["tags"])


def test_run_agent_stops_on_a_bad_key_before_reading_anything(tmp_path, monkeypatch):
    monkeypatch.setenv(SWITCH, "true")
    monkeypatch.setenv(KEY_ENV, "lsv2_...")
    with pytest.raises(SystemExit, match="unset LANGSMITH_TRACING") as err:
        _script("run_agent").main(["--mock", "--raw", str(tmp_path / "nothing")])
    assert "lsv2_..." not in str(err.value)


class FakeRun:
    def __init__(self, **kw: Any):
        self.__dict__.update(kw)


class FakeRuns:
    def __init__(self, llm_runs: list[FakeRun]):
        self.llm_runs = llm_runs
        self.asked: list[dict] = []

    async def query(self, **kw: Any):
        self.asked.append(kw)
        if kw.get("is_root"):
            yield FakeRun(total_tokens=0, prompt_tokens=0, completion_tokens=0, total_cost=0)
            return
        for run in self.llm_runs:
            yield run


class FakeClient:
    """The two calls the script makes: a project by name, and runs by query."""

    def __init__(self, llm_runs: list[FakeRun]):
        self.runs = FakeRuns(llm_runs)

    def read_project(self, *, project_name: str) -> FakeRun:
        return FakeRun(id="project-1", name=project_name)


def test_reconcile_trace_reads_the_trace_of_the_last_traced_run(tmp_path, monkeypatch, capsys):
    runs = tmp_path / "runs.jsonl"
    lines = [
        {"run_id": "a", "task_id": "D0", "variant": "specialists", "meta": {}, "steps": []},
        {
            "run_id": "b",
            "task_id": "D1",
            "variant": "single",
            "meta": {"trace_id": "t-1"},
            "steps": [_step("triage", 100, 10, 0.00015)],
        },
    ]
    runs.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    agreeing = FakeClient(
        [FakeRun(name="triage", prompt_tokens=100, completion_tokens=10, total_cost=0.00015)]
    )
    monkeypatch.setenv(KEY_ENV, FAKE_KEY)
    monkeypatch.setattr(tracing, "make_client", lambda key, **_: agreeing)

    mod = _script("reconcile_trace")
    assert mod.main(["--runs", str(runs), "--wait", "0"]) == 0
    first = agreeing.runs.asked[0]
    assert (first["trace_id"], first["project_ids"], first["run_type"]) == (
        "t-1",
        ["project-1"],
        "llm",
    )
    assert "Agree" in capsys.readouterr().out

    off = FakeClient([FakeRun(name="triage", prompt_tokens=90, completion_tokens=10, total_cost=0)])
    monkeypatch.setattr(tracing, "make_client", lambda key, **_: off)
    assert mod.main(["--runs", str(runs), "--wait", "0"]) == 1
    assert "DISAGREE on: triage" in capsys.readouterr().out
