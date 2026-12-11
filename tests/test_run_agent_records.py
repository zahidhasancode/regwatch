"""What scripts/run_agent.py records about each document it decides on."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _module():
    spec = importlib.util.spec_from_file_location("run_agent", ROOT / "scripts" / "run_agent.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_decision_record_names_the_bytes_the_agent_read():
    """A label is checked against the version the agent read; without the
    sha256 here, a re-crawled document could be labelled against new text."""
    mod = _module()
    doc = {"doc_id": "BOE-A-1", "source": "boe", "sha256": "c" * 64, "title": "t"}
    rec = mod.decision_record(doc, {}, "triaged_out", None, {"id": "lexflow-ai", "version": 2})
    assert rec["sha256"] == "c" * 64
    assert rec["profile_version"] == 2
    assert rec["company"] == "lexflow-ai"


def test_the_decision_record_names_the_panel_that_decided():
    mod = _module()
    doc = {"doc_id": "BOE-A-1", "title": "t"}
    profile = {"id": "lexflow-ai"}
    assert mod.decision_record(doc, {}, "triaged_out", None, profile)["crew"] == "langgraph"
    rec = mod.decision_record(doc, {}, "triaged_out", None, profile, crew="crewai")
    assert rec["crew"] == "crewai"


def test_the_crew_switch_selects_the_panel_and_defaults_to_langgraph():
    mod = _module()
    default = mod.agent_config(mod.parser().parse_args([]), "m")
    assert default.crew == "langgraph"
    assert (default.mode, default.triage_model, default.draft_model) == ("specialists", "m", "m")

    crew = mod.agent_config(mod.parser().parse_args(["--crew", "crewai", "--single"]), "m")
    assert (crew.crew, crew.mode) == ("crewai", "single")

    with pytest.raises(SystemExit):
        mod.parser().parse_args(["--crew", "autogen"])


def test_asking_for_the_crew_without_the_extra_stops_before_anything_runs(tmp_path):
    if importlib.util.find_spec("crewai") is not None:
        pytest.skip("CrewAI is installed here")
    with pytest.raises(SystemExit, match="make install-crewai"):
        # No key, store or profile is touched: this fails on the extra first.
        _module().main(["--crew", "crewai", "--raw", str(tmp_path / "nothing")])
