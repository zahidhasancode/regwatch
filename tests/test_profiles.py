"""Company profiles, and what the model is told about the company."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from regwatch.agent.graph import build_agent, run_once
from regwatch.agent.llm import ScriptedLLM
from regwatch.profiles import CRITERIA, company_view, load_profile

PROFILES = sorted((Path(__file__).resolve().parents[1] / "evals" / "profiles").glob("*.json"))


@pytest.mark.parametrize("path", PROFILES, ids=lambda p: p.stem)
def test_every_shipped_profile_loads_and_says_it_freezes(path):
    data = load_profile(path)
    assert data["id"] == path.stem
    assert data["relevant_when"] and data["not_relevant_when"]
    # Changing a profile after labelling silently invalidates the labels, so
    # each one must say so where an editor will read it.
    assert "labelling" in " ".join(data["description"]).lower()


def test_the_lexflow_profile_is_agreed_and_not_legal_services():
    data = load_profile(Path(__file__).resolve().parents[1] / "evals/profiles/lexflow-ai.json")
    assert data["status"].startswith("agreed with the owner")
    assert data["profile"]["provides_legal_services"] is False


def test_company_view_carries_the_criteria_with_the_facts():
    data = {
        "id": "x",
        "profile": {"sector": "software"},
        "relevant_when": ["AI duties"],
        "not_relevant_when": ["fisheries"],
    }
    view = company_view(data)
    assert view == {
        "sector": "software",
        "relevant_when": ["AI duties"],
        "not_relevant_when": ["fisheries"],
    }
    view["relevant_when"].append("changed")
    assert data["relevant_when"] == ["AI duties"], "the view must not alias the profile"


def test_a_profile_without_criteria_is_refused(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"id": "p", "profile": {}, "relevant_when": []}))
    with pytest.raises(ValueError, match="not_relevant_when"):
        load_profile(path)


def test_every_judging_prompt_carries_the_criteria():
    company = {"sector": "legal technology", "relevant_when": ["work permits moving to a region"]}
    company["not_relevant_when"] = ["fisheries"]
    llm = ScriptedLLM(
        replies=[
            json.dumps({"maybe_relevant": True, "why": "y"}),
            json.dumps({"relevant": False, "why": "n", "confidence": "high"}),
        ]
    )
    doc = {"document_id": "D1", "title": "Decree", "text": "Article 1\nText."}
    run_once(build_agent(llm=llm), doc, company, thread_id="p")

    assert len(llm.prompts) == 2, "triage and one assessor"
    for system, user in llm.prompts:
        for key in CRITERIA:
            assert key in system, "the prompt must tell the model to use the criteria"
        assert "work permits moving to a region" in user
        assert "fisheries" in user
