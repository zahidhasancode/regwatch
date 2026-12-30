"""scripts/label.py end to end: a run's queue, blind, into the golden set."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from pathlib import Path

from regwatch.sources.base import DocumentRef, FetchedDocument, RawStore

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "label.py"
PROFILE = ROOT / "evals" / "profiles" / "lexflow-ai.json"

AGENT_SECRETS = ("ZZ-TRIAGE-REASON", "ZZ-BRIEF-TEXT", "triaged_out", "awaiting_approval")


def _store(tmp_path) -> tuple[RawStore, dict[str, str]]:
    store = RawStore(tmp_path / "raw")
    shas = {}
    for doc_id in ("D1", "D2", "D3"):
        ref = DocumentRef(
            source="eur-lex",
            doc_id=doc_id,
            title=f"Regulation {doc_id}",
            published=date(2026, 12, 1),
            language="eng",
            url="https://example.invalid",
        )
        content = f"<html><body><p>Body of {doc_id} about residence permits.</p></body></html>"
        doc = FetchedDocument(ref=ref, content=content.encode(), content_type="text/html")
        store.put(doc)
        shas[doc_id] = doc.sha256
    return store, shas


def _run(tmp_path, outcomes: dict[str, str]) -> Path:
    path = tmp_path / "decisions.jsonl"
    version = json.loads(PROFILE.read_text())["version"]
    with path.open("w") as fh:
        for doc_id, ended in outcomes.items():
            fh.write(
                json.dumps(
                    {
                        "company": "lexflow-ai",
                        "profile_version": version,
                        "document_id": doc_id,
                        "source": "eur-lex",
                        "title": f"Regulation {doc_id}",
                        "published": "2026-12-01",
                        "outcome": ended,
                        "triage": {"why": "ZZ-TRIAGE-REASON"},
                        "brief": "ZZ-BRIEF-TEXT",
                    }
                )
                + "\n"
            )
    return path


def _label(tmp_path, answers: str, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--run",
            str(tmp_path / "decisions.jsonl"),
            "--raw",
            str(tmp_path / "raw"),
            "--golden",
            str(tmp_path / "golden.json"),
            "--by",
            "owner",
            *extra,
        ],
        input=answers,
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=60,
    )


def test_labels_a_run_blind_with_full_provenance(tmp_path):
    _, shas = _store(tmp_path)
    run = _run(tmp_path, {"D1": "awaiting_approval", "D2": "triaged_out", "D3": "triaged_out"})

    # three documents: yes (reason, accept the citation), no, unsure
    out = _label(tmp_path, "y\nnames a filing deadline\n\nn\n\nu\n\n")
    assert out.returncode == 0, out.stderr

    for secret in AGENT_SECRETS:
        assert secret not in out.stdout, f"the labeller was shown {secret!r}"

    golden = json.loads((tmp_path / "golden.json").read_text())
    assert golden["profile"] == "lexflow-ai"
    tasks = {t["input"]["document_id"]: t for t in golden["tasks"]}
    assert len(tasks) == 3
    assert sorted(
        t["expected"]["relevant"] for t in tasks.values() if t["expected"]["relevant"] is not None
    ) == [False, True]
    for doc_id, task in tasks.items():
        p = task["provenance"]
        assert p["labelled_by"] == "owner"
        assert p["labelled_at"]
        assert p["profile"] == "lexflow-ai"
        assert p["profile_version"] == json.loads(PROFILE.read_text())["version"]
        assert p["sha256"] == shas[doc_id] == task["input"]["sha256"]
        assert p["origin"] == "label.py"
        assert p["queue"]["seed"] == 20261205
        assert p["queue"]["run"] == "decisions.jsonl"
        assert len(p["queue"]["run_sha256"]) == 64
        assert p["queue"]["position"] in {1, 2, 3}
    assert run.exists()


def test_a_relevant_document_records_the_passages_that_matter(tmp_path):
    store, _ = _store(tmp_path)
    ref = DocumentRef(
        source="eur-lex",
        doc_id="D9",
        title="Regulation D9",
        published=date(2026, 12, 1),
        language="eng",
        url="https://example.invalid",
    )
    content = (
        "<html><body><p>Recitals.</p><p>Article 1</p><p>Scope.</p>"
        "<p>Article 2</p><p>Filing deadlines.</p><p>Article 3</p><p>Fees.</p></body></html>"
    )
    store.put(FetchedDocument(ref=ref, content=content.encode(), content_type="text/html"))
    _run(tmp_path, {"D9": "awaiting_approval"})

    # yes, a reason, accept the citation, a mistyped pick, then Articles 2 and 3
    out = _label(tmp_path, "y\nfiling rules\n\n9\n3-4\n")
    assert out.returncode == 0, out.stderr
    assert "outside 1-4" in out.stdout
    assert "  1. Preamble" in out.stdout
    assert "won't count towards search accuracy" in out.stdout, "enter's cost is stated"

    task = json.loads((tmp_path / "golden.json").read_text())["tasks"][0]
    assert task["expected"] == {
        "relevant": True,
        "must_cite": "D9",
        "relevant_citations": ["D9 Article 2", "D9 Article 3"],
    }
    for secret in AGENT_SECRETS:
        assert secret not in out.stdout


def test_the_default_profile_is_lexflow(tmp_path):
    _store(tmp_path)
    _run(tmp_path, {"D1": "triaged_out"})
    out = _label(tmp_path, "q\n")
    assert out.returncode == 0, out.stderr
    assert "(lexflow-ai v" in out.stdout


def test_stopping_and_restarting_resumes_where_it_left_off(tmp_path):
    _store(tmp_path)
    _run(tmp_path, {"D1": "triaged_out", "D2": "triaged_out", "D3": "not_relevant"})
    assert _label(tmp_path, "n\n\nq\n").returncode == 0
    stats = _label(tmp_path, "", "--stats")
    assert "pending      2" in stats.stdout


def test_a_document_whose_bytes_do_not_match_is_not_shown(tmp_path):
    store, shas = _store(tmp_path)
    blob = tmp_path / "raw" / "eur-lex" / "D1" / f"{shas['D1']}.bin"
    blob.write_bytes(b"<html>tampered</html>")
    _run(tmp_path, {"D1": "triaged_out"})
    out = _label(tmp_path, "y\n\n\n")
    assert "do not match" in out.stdout
    assert not (tmp_path / "golden.json").exists()


def test_a_missing_run_file_stops_with_an_explanation(tmp_path):
    _store(tmp_path)
    out = _label(tmp_path, "")
    assert out.returncode != 0
    assert "No decisions file" in out.stderr


def test_a_run_made_with_another_profile_version_is_refused(tmp_path):
    _store(tmp_path)
    path = _run(tmp_path, {"D1": "triaged_out"})
    row = json.loads(path.read_text())
    row["profile_version"] = 1
    path.write_text(json.dumps(row) + "\n")
    out = _label(tmp_path, "")
    assert out.returncode != 0
    assert "version" in out.stderr
