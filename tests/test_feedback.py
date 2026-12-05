"""Approving or rejecting a brief writes a golden-set entry."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from regwatch.api.app import create_app
from regwatch.approvals import ApprovalStore, PendingBrief
from regwatch.evals.feedback import REJECT_REASONS, GoldenFeed, source_of
from regwatch.evals.harness import load_tasks
from regwatch.evals.labelling import GoldenSet

ROOT = Path(__file__).resolve().parents[1]
SHA = "b" * 64


@pytest.fixture
def profiles(tmp_path) -> Path:
    d = tmp_path / "profiles"
    d.mkdir()
    shutil.copy(ROOT / "evals" / "profiles" / "lexflow-ai.json", d / "lexflow-ai.json")
    return d


@pytest.fixture
def golden(tmp_path) -> Path:
    return tmp_path / "golden.json"


@pytest.fixture
def store(tmp_path) -> ApprovalStore:
    return ApprovalStore(tmp_path / "approvals")


@pytest.fixture
def client(store, golden, profiles) -> TestClient:
    return TestClient(create_app(store, feed=GoldenFeed(golden, profiles)))


def brief(**kw) -> PendingBrief:
    version = json.loads((ROOT / "evals/profiles/lexflow-ai.json").read_text())["version"]
    base = dict(
        document_id="BOE-A-2026-25445",
        title="Real Decreto sobre autorizaciones de residencia",
        brief="Renewals move to a new channel [BOE-A-2026-25445].",
        citations=["BOE-A-2026-25445"],
        company="lexflow-ai",
        published="2026-12-02",
        source="boe",
        language="spa",
        sha256=SHA,
        profile_version=version,
    )
    base.update(kw)
    return PendingBrief(**base)


def decide(client, b, decision, reason="", note=""):
    return client.post(
        f"/brief/{b.id}/decide",
        data={"decision": decision, "reviewer": "owner", "reason": reason, "note": note},
        follow_redirects=False,
    )


def task(golden: Path, doc_id: str) -> dict:
    tasks = json.loads(golden.read_text())["tasks"]
    return next(t for t in tasks if t["input"]["document_id"] == doc_id)


def test_approve_writes_a_relevant_entry_with_provenance(client, store, golden):
    b = store.put(brief())
    assert decide(client, b, "approved", note="clients must refile").status_code == 303

    t = task(golden, "BOE-A-2026-25445")
    assert t["expected"] == {"relevant": True, "must_cite": "BOE-A-2026-25445"}
    p = t["provenance"]
    assert p["labelled_by"] == "owner"
    assert p["labelled_at"]
    assert p["profile"] == "lexflow-ai"
    assert p["profile_version"] == b.profile_version
    assert p["sha256"] == SHA == t["input"]["sha256"]
    assert p["origin"] == "approval-queue"
    assert p["brief_id"] == b.id
    assert t["input"]["language"] == "spa"


@pytest.mark.parametrize(
    "reason,relevant", [(slug, label) for slug, (_, label) in REJECT_REASONS.items()]
)
def test_each_reject_reason_makes_its_label(client, store, golden, reason, relevant):
    b = store.put(brief())
    decide(client, b, "rejected", reason=reason)
    t = task(golden, "BOE-A-2026-25445")
    assert t["expected"]["relevant"] is relevant
    assert t["provenance"]["failure"] == reason
    if relevant is None:
        assert "unsure" in t["tags"]


def test_changing_your_mind_keeps_the_first_label_in_history(client, store, golden):
    b = store.put(brief())
    decide(client, b, "approved")
    decide(client, b, "rejected", reason="not_relevant")
    t = task(golden, "BOE-A-2026-25445")
    assert t["expected"]["relevant"] is False
    assert t["history"][0]["expected"]["relevant"] is True
    assert len(store.get(b.id).reviews) == 2


def test_the_brief_records_what_happened_to_its_label(client, store):
    b = store.put(brief())
    decide(client, b, "approved")
    review = store.get(b.id).reviews[0]
    assert review["golden"].startswith("golden set: added as relevant")
    assert "golden set: added as relevant" in client.get(f"/brief/{b.id}").text


def test_a_brief_for_another_company_is_decided_but_not_labelled(client, store, golden):
    b = store.put(brief(company="spanish-software-sme"))
    decide(client, b, "approved")
    assert store.get(b.id).status == "approved"
    assert "not added" in store.get(b.id).reviews[0]["golden"]
    assert not golden.exists()


def test_a_golden_set_of_another_profile_is_not_touched(store, golden, profiles):
    other = GoldenSet.load(golden, profile_id="spanish-software-sme")
    other.tasks.append(
        {
            "id": "x",
            "tags": [],
            "input": {"document_id": "X"},
            "expected": {"relevant": False},
            "provenance": {"profile": "spanish-software-sme"},
        }
    )
    other.save()
    before = golden.read_text()
    c = TestClient(create_app(store, feed=GoldenFeed(golden, profiles)))
    b = store.put(brief())
    decide(c, b, "approved")
    assert golden.read_text() == before
    assert "not added" in store.get(b.id).reviews[0]["golden"]


def test_a_brief_made_with_another_profile_version_is_not_labelled(client, store, golden):
    b = store.put(brief(profile_version=1))
    decide(client, b, "approved")
    assert "not added" in store.get(b.id).reviews[0]["golden"]
    assert not golden.exists()


def test_old_briefs_get_their_sha_from_the_store_when_it_is_certain(store, golden, profiles):
    feed = GoldenFeed(golden, profiles, resolve_sha256=lambda source, doc: SHA)
    c = TestClient(create_app(store, feed=feed))
    b = store.put(brief(sha256=None, source="", language=""))
    decide(c, b, "approved")
    t = task(golden, "BOE-A-2026-25445")
    assert t["provenance"]["sha256"] == SHA
    assert t["input"]["source"] == "boe"


def test_without_a_feed_decisions_are_recorded_and_nothing_else(store, golden):
    c = TestClient(create_app(store))
    b = store.put(brief())
    decide(c, b, "approved")
    assert store.get(b.id).status == "approved"
    assert not golden.exists()


def test_queue_entries_load_in_the_eval_harness(client, store, golden):
    decide(client, store.put(brief()), "approved")
    decide(
        client,
        store.put(brief(document_id="32026R0001", source="eur-lex")),
        "rejected",
        reason="not_relevant",
    )
    tasks = {t.input["document_id"]: t for t in load_tasks(golden)}
    assert tasks["BOE-A-2026-25445"].expected["relevant"] is True
    assert tasks["32026R0001"].expected["relevant"] is False
    assert tasks["32026R0001"].provenance["origin"] == "approval-queue"


def test_the_form_offers_every_reason(client, store):
    text = client.get(f"/brief/{store.put(brief()).id}").text
    for slug in REJECT_REASONS:
        assert f'value="{slug}"' in text


def test_source_of_tells_boe_from_celex():
    assert source_of("BOE-A-2026-1") == "boe"
    assert source_of("32026R0001") == "eur-lex"
