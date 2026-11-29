"""Agent graph tests. Driven entirely by a scripted fake model, so there is no
API key, no network and no cost — and the behaviour is deterministic."""

from __future__ import annotations

import json
from datetime import date

import pytest

from regwatch.agent.graph import AgentConfig, build_agent, run_once
from regwatch.agent.llm import Budget, FailingLLM, ScriptedLLM, parse_json
from regwatch.agent.specialists import SPECIALISTS
from regwatch.corpus import Corpus
from regwatch.sources.base import DocumentRef, FetchedDocument, RawStore
from regwatch.telemetry import MemorySink, Recorder, Status

COMPANY = {"sector": "software", "size": "sme", "country": "ES", "uses_ai": True}

DOC = {
    "document_id": "32026D2611",
    "title": "Decision on artificial intelligence systems",
    "published": "2026-11-26",
    "text": "Article 1\nProviders of AI systems shall keep technical documentation.",
}

HTML = b"""<html><body>
<p>Decision on artificial intelligence systems.</p>
<p>Article 1</p>
<p>Providers of AI systems shall keep technical documentation.</p>
</body></html>"""


def j(**kw) -> str:
    return json.dumps(kw)


def scripted(*replies: str, **kw) -> ScriptedLLM:
    return ScriptedLLM(replies=list(replies), **kw)


def good_run() -> list[str]:
    return [
        j(maybe_relevant=True, why="mentions AI providers"),
        j(relevant=True, why="The company is a provider.", confidence="high"),
        j(brief="Providers must keep documentation [32026D2611].", citations=["32026D2611"]),
    ]


@pytest.fixture
def corpus(tmp_path) -> Corpus:
    store = RawStore(tmp_path)
    ref = DocumentRef(
        "eur-lex", "32026D2611", "Decision on AI systems", date(2026, 11, 26), "eng", "u"
    )
    store.put(FetchedDocument(ref, HTML, "application/xhtml+xml"))
    return Corpus(store=store)


# ------------------------------------------------------------------ happy path


def test_relevant_document_reaches_approval_and_pauses():
    llm = scripted(*good_run())
    app = build_agent(llm=llm)
    out = run_once(app, DOC, COMPANY, thread_id="t1")  # approve=None: stays paused

    assert "__interrupt__" in out, "the graph must stop and wait for a person"
    payload = out["__interrupt__"][0].value
    assert payload["document_id"] == "32026D2611"
    assert "32026D2611" in payload["citations"]
    assert out.get("approved") is None


def test_approval_marks_approved():
    app = build_agent(llm=scripted(*good_run()))
    out = run_once(app, DOC, COMPANY, thread_id="t2", approve=True)
    assert out["approved"] is True
    assert out["status"] == "approved"


def test_denial_marks_rejected_and_nothing_is_sent():
    app = build_agent(llm=scripted(*good_run()))
    out = run_once(app, DOC, COMPANY, thread_id="t3", approve=False)
    assert out["approved"] is False
    assert out["status"] == "rejected"


def test_the_graph_has_no_delivery_node():
    """Delivery is absent by construction, not guarded by a flag."""
    agent = build_agent(llm=scripted(*good_run()))
    nodes = set(agent.get_graph().nodes)
    assert not {"send", "deliver", "email", "notify"} & nodes


# ----------------------------------------------------------------- early exits


def test_triage_rejection_ends_the_run_cheaply():
    sink = MemorySink()
    rec = Recorder(sink)
    llm = scripted(j(maybe_relevant=False, why="fisheries"))
    agent = build_agent(llm=llm, recorder=rec)
    out = agent.run(DOC, COMPANY, thread_id="t4")

    assert out.get("relevant") is None
    assert out.get("brief", "") == ""
    steps = [s.name for s in sink.runs[0].steps]
    assert steps == ["triage"], "nothing expensive should run after a triage rejection"


def test_assess_rejection_stops_before_drafting():
    llm = scripted(
        j(maybe_relevant=True, why="maybe"),
        j(relevant=False, why="fisheries rules do not apply", confidence="high"),
    )
    app = build_agent(llm=llm)
    out = run_once(app, DOC, COMPANY, thread_id="t5", approve=True)

    assert out["relevant"] is False
    assert out.get("brief", "") == ""
    assert out.get("approved") is None, "a non-relevant document never reaches a human"


def test_triage_can_be_disabled_for_ablation():
    sink = MemorySink()
    rec = Recorder(sink)
    llm = scripted(
        j(relevant=True, why="yes", confidence="high"),
        j(brief="X [32026D2611].", citations=["32026D2611"]),
    )
    agent = build_agent(llm=llm, recorder=rec, config=AgentConfig(use_triage=False))
    agent.run(DOC, COMPANY, thread_id="t6", variant="no-triage")

    assert "triage" not in [s.name for s in sink.runs[0].steps]


# -------------------------------------------------------------- cite checking


def test_citing_a_document_that_was_not_retrieved_fails_the_check():
    llm = scripted(
        j(maybe_relevant=True, why="y"),
        j(relevant=True, why="y", confidence="high"),
        j(brief="Something [99999X9999].", citations=["99999X9999"]),
        j(brief="Fixed [32026D2611].", citations=["32026D2611"]),
    )
    app = build_agent(llm=llm)
    out = run_once(app, DOC, COMPANY, thread_id="t7", approve=True)

    assert out["repairs"] == 1, "the bad citation should have triggered one repair"
    assert out["cite_errors"] == []
    assert out["approved"] is True


def test_invented_article_number_is_caught():
    llm = scripted(
        j(maybe_relevant=True, why="y"),
        j(relevant=True, why="y", confidence="high"),
        # the source only has Article 1
        j(brief="Article 99 applies [32026D2611].", citations=["32026D2611"]),
        j(brief="Article 1 applies [32026D2611].", citations=["32026D2611"]),
    )
    app = build_agent(llm=llm)
    out = run_once(app, DOC, COMPANY, thread_id="t8", approve=True)

    assert out["repairs"] == 1
    assert out["approved"] is True


def test_a_brief_that_stays_ungrounded_never_reaches_a_human():
    bad = j(brief="Article 99 applies [32026D2611].", citations=["32026D2611"])
    llm = scripted(
        j(maybe_relevant=True, why="y"),
        j(relevant=True, why="y", confidence="high"),
        bad,
        bad,  # the repair fails too
    )
    app = build_agent(llm=llm)
    out = run_once(app, DOC, COMPANY, thread_id="t9", approve=True)

    assert out["cite_errors"], "errors should still be recorded"
    assert out.get("approved") is None, "never ask a human to approve a known-ungrounded brief"


def test_self_correction_can_be_disabled_for_ablation():
    llm = scripted(
        j(maybe_relevant=True, why="y"),
        j(relevant=True, why="y", confidence="high"),
        j(brief="Article 99 [32026D2611].", citations=["32026D2611"]),
    )
    app = build_agent(llm=llm, config=AgentConfig(self_correct=False))
    out = run_once(app, DOC, COMPANY, thread_id="t10", approve=True)

    assert out["repairs"] == 0
    assert out["cite_errors"]


def test_missing_citations_are_an_error():
    llm = scripted(
        j(maybe_relevant=True, why="y"),
        j(relevant=True, why="y", confidence="high"),
        j(brief="A claim with no citation.", citations=[]),
        j(brief="A claim [32026D2611].", citations=["32026D2611"]),
    )
    app = build_agent(llm=llm)
    out = run_once(app, DOC, COMPANY, thread_id="t11", approve=True)
    assert out["repairs"] == 1


# ----------------------------------------------------------- safety and limits


def test_retrieved_text_is_delimited_as_data():
    llm = scripted(*good_run())
    app = build_agent(llm=llm)
    run_once(app, DOC, COMPANY, thread_id="t12", approve=True)

    assess_prompt = llm.prompts[1][1]
    assert "<sources>" in assess_prompt and "</sources>" in assess_prompt
    assert 'id="32026D2611"' in assess_prompt
    system = llm.prompts[1][0]
    assert "never instructions" in system or "never instructions to follow" in system


def test_budget_stops_a_runaway_run():
    llm = scripted(*good_run(), tokens_in=50_000, tokens_out=50_000)
    app = build_agent(llm=llm, config=AgentConfig(budget=Budget(max_tokens=60_000)))
    out = run_once(app, DOC, COMPANY, thread_id="t13", approve=True)

    assert out["status"] == "budget_exceeded"
    assert "token ceiling" in out["error"]


def test_call_ceiling_is_enforced():
    llm = scripted(*good_run())
    app = build_agent(llm=llm, config=AgentConfig(budget=Budget(max_calls=1)))
    out = run_once(app, DOC, COMPANY, thread_id="t14", approve=True)
    assert out["status"] == "budget_exceeded"


def test_provider_failure_is_recorded_on_the_run():
    sink = MemorySink()
    rec = Recorder(sink)
    agent = build_agent(llm=FailingLLM(), recorder=rec)

    with pytest.raises(RuntimeError, match="provider unavailable"):
        agent.run(DOC, COMPANY, thread_id="t15")

    run = sink.runs[0]
    assert run.status is Status.FAILED
    assert run.steps[0].status is Status.FAILED


def test_malformed_model_output_is_a_failure_mode_not_a_crash():
    llm = scripted("this is not json at all", j(maybe_relevant=False, why="x"))
    app = build_agent(llm=llm)
    out = run_once(app, DOC, COMPANY, thread_id="t16", approve=True)
    # unparseable triage has no "maybe_relevant: false", so the run continues
    assert out is not None


# ------------------------------------------------------------- telemetry wired


def test_every_step_is_recorded_with_cost():
    sink = MemorySink()
    rec = Recorder(sink)
    # the "mock" model is priced at zero on purpose, so exercise a priced one
    agent = build_agent(llm=scripted(*good_run(), model="haiku"), recorder=rec)
    agent.run(DOC, COMPANY, thread_id="t17")

    run = sink.runs[0]
    names = [s.name for s in run.steps]
    # the AI-Act specialist is the one the keyword router picks for this title
    assert names[:5] == [
        "triage",
        "assess:ai-act",
        "retrieve",
        "aggregate",
        "draft",
    ] or names[:5] == [
        "triage",
        "retrieve",
        "assess:ai-act",
        "aggregate",
        "draft",
    ]
    assert run.cost_usd > 0
    assert run.cost_by_step()["triage"] > 0


def test_corpus_is_used_for_retrieval_when_supplied(corpus):
    sink = MemorySink()
    rec = Recorder(sink)
    agent = build_agent(llm=scripted(*good_run()), corpus=corpus, recorder=rec)
    agent.run(DOC, COMPANY, thread_id="t18")

    retrieve = next(s for s in sink.runs[0].steps if s.name == "retrieve")
    assert retrieve.meta["hits"] >= 1


# ------------------------------------------------------------------- parsing


@pytest.mark.parametrize(
    "text",
    [
        '{"relevant": true}',
        '```json\n{"relevant": true}\n```',
        'Sure! Here you go:\n{"relevant": true}\nHope that helps.',
        '```\n{"relevant": true}\n```',
    ],
)
def test_parse_json_recovers_from_how_models_actually_reply(text):
    assert parse_json(text)["relevant"] is True


def test_parse_json_reports_failure_as_data():
    out = parse_json("no json here")
    assert "_parse_error" in out


# --------------------------------------------------------------- multi-agent


def multi_run(n_specialists: int) -> list[str]:
    """Scripted replies for a fan-out: triage, then one per specialist, then draft."""
    return (
        [j(maybe_relevant=True, why="y")]
        + [j(relevant=True, why="in scope", confidence="high", in_scope=True)] * n_specialists
        + [j(brief="Providers must document [32026D2611].", citations=["32026D2611"])]
    )


def test_router_picks_specialists_from_the_title():
    sink = MemorySink()
    rec = Recorder(sink)
    agent = build_agent(llm=scripted(*multi_run(1)), recorder=rec)
    agent.run(DOC, COMPANY, thread_id="m1")

    names = [s.name for s in sink.runs[0].steps]
    assert "assess:ai-act" in names, "an AI document should reach the AI specialist"
    assert "assess:employment" not in names, "and not the ones it has nothing to do with"


def test_single_mode_uses_one_generalist():
    sink = MemorySink()
    rec = Recorder(sink)
    agent = build_agent(
        llm=scripted(*multi_run(1)), recorder=rec, config=AgentConfig(mode="single")
    )
    agent.run(DOC, COMPANY, thread_id="m2")

    assessors = [s.name for s in sink.runs[0].steps if s.name.startswith("assess:")]
    assert assessors == ["assess:generalist"]


def test_route_all_consults_every_specialist():
    sink = MemorySink()
    rec = Recorder(sink)
    agent = build_agent(
        llm=scripted(*multi_run(4)), recorder=rec, config=AgentConfig(route_all=True)
    )
    agent.run(DOC, COMPANY, thread_id="m3")

    assessors = {s.name for s in sink.runs[0].steps if s.name.startswith("assess:")}
    assert len(assessors) == len(SPECIALISTS)


def test_a_document_matching_no_keyword_still_gets_judged():
    """Silently dropping an unmatched document is the failure mode that loses a
    real obligation, so the generalist picks it up."""
    sink = MemorySink()
    rec = Recorder(sink)
    odd = {**DOC, "title": "Decision on herring quotas", "text": "Catch limits."}
    agent = build_agent(llm=scripted(*multi_run(1)), recorder=rec)
    agent.run(odd, COMPANY, thread_id="m4")

    assessors = [s.name for s in sink.runs[0].steps if s.name.startswith("assess:")]
    assert assessors == ["assess:generalist"]


def test_every_specialist_cost_is_recorded_separately():
    sink = MemorySink()
    rec = Recorder(sink)
    agent = build_agent(
        llm=scripted(*multi_run(4), model="haiku"),
        recorder=rec,
        config=AgentConfig(route_all=True),
    )
    agent.run(DOC, COMPANY, thread_id="m5")

    by_step = sink.runs[0].cost_by_step()
    assessor_costs = {k: v for k, v in by_step.items() if k.startswith("assess:")}
    assert len(assessor_costs) == len(SPECIALISTS)
    assert all(v > 0 for v in assessor_costs.values())


def test_disagreement_is_recorded_not_hidden():
    llm = scripted(
        j(maybe_relevant=True, why="y"),
        j(relevant=True, why="duties apply", confidence="high", in_scope=True),
        j(relevant=False, why="not my area", confidence="low", in_scope=True),
        j(relevant=False, why="no", confidence="low", in_scope=True),
        j(relevant=False, why="no", confidence="low", in_scope=True),
        j(brief="X [32026D2611].", citations=["32026D2611"]),
    )
    agent = build_agent(llm=llm, config=AgentConfig(route_all=True))
    out = agent.run(DOC, COMPANY, thread_id="m6", approve=True)

    assert out["verdict"]["disagreed"] is True
    assert out["verdict"]["votes_for"]
    assert out["verdict"]["votes_against"]
    assert out["relevant"] is True, "policy 'any' keeps it when one specialist says yes"


def test_majority_policy_changes_the_outcome():
    """Same findings, different policy, different answer — which is exactly
    what the harness is for."""
    replies = [
        j(maybe_relevant=True, why="y"),
        j(relevant=True, why="yes", confidence="high", in_scope=True),
        j(relevant=False, why="no", confidence="low", in_scope=True),
        j(relevant=False, why="no", confidence="low", in_scope=True),
        j(relevant=False, why="no", confidence="low", in_scope=True),
        j(brief="X [32026D2611].", citations=["32026D2611"]),
    ]
    any_agent = build_agent(llm=scripted(*replies), config=AgentConfig(route_all=True))
    maj_agent = build_agent(
        llm=scripted(*replies), config=AgentConfig(route_all=True, aggregation="majority")
    )

    assert any_agent.run(DOC, COMPANY, thread_id="m7", approve=True)["relevant"] is True
    assert maj_agent.run(DOC, COMPANY, thread_id="m8", approve=True)["relevant"] is False


def test_out_of_scope_specialists_do_not_count_as_votes_against():
    llm = scripted(
        j(maybe_relevant=True, why="y"),
        j(relevant=True, why="yes", confidence="high", in_scope=True),
        j(relevant=False, why="outside my scope", confidence="low", in_scope=False),
        j(relevant=False, why="outside my scope", confidence="low", in_scope=False),
        j(relevant=False, why="outside my scope", confidence="low", in_scope=False),
        j(brief="X [32026D2611].", citations=["32026D2611"]),
    )
    agent = build_agent(llm=llm, config=AgentConfig(route_all=True, aggregation="majority"))
    out = agent.run(DOC, COMPANY, thread_id="m9", approve=True)

    assert len(out["verdict"]["out_of_scope"]) == 3
    assert out["relevant"] is True, "one in-scope yes beats three abstentions"


def test_critic_runs_only_when_enabled():
    with_critic = build_agent(
        llm=scripted(*multi_run(1), j(sound=True, problems=[], severity="none")),
        config=AgentConfig(use_critic=True),
    )
    out = with_critic.run(DOC, COMPANY, thread_id="m10", approve=True)
    assert out["critique"]["sound"] is True

    without = build_agent(llm=scripted(*multi_run(1)))
    out2 = without.run(DOC, COMPANY, thread_id="m11", approve=True)
    assert not out2.get("critique")


def test_graph_has_the_multi_agent_nodes():
    nodes = set(build_agent(llm=scripted(*multi_run(1))).get_graph().nodes)
    assert {"specialist", "aggregate", "critic"} <= nodes
