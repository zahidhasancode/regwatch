"""What scripts/run_agent.py records about each document it decides on."""

from __future__ import annotations

import importlib.util
from pathlib import Path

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
