from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from regwatch.api.app import create_app
from regwatch.approvals import ApprovalStore, PendingBrief


def mk(**kw) -> PendingBrief:
    base = dict(
        document_id="32026D2611",
        title="Decision on artificial intelligence systems",
        brief="Providers must keep technical documentation [32026D2611].",
        citations=["32026D2611"],
        why="The company is a provider of AI systems.",
        company="spanish-software-sme",
        published="2026-11-26",
        cost_usd=0.0096,
        latency_ms=4210.0,
    )
    base.update(kw)
    return PendingBrief(**base)


@pytest.fixture
def store(tmp_path) -> ApprovalStore:
    return ApprovalStore(tmp_path)


@pytest.fixture
def client(store) -> TestClient:
    return TestClient(create_app(store))


# -------------------------------------------------------------------- store


def test_put_and_get_round_trip(store):
    brief = store.put(mk())
    loaded = store.get(brief.id)
    assert loaded.document_id == "32026D2611"
    assert loaded.status == "pending"
    assert loaded.citations == ["32026D2611"]


def test_unknown_brief_is_none(store):
    assert store.get("nope") is None


def test_decisions_are_append_only(store):
    brief = store.put(mk())
    store.decide(brief.id, "approved", by="zahid", note="looks right")
    store.decide(brief.id, "rejected", by="zahid", note="changed my mind")

    final = store.get(brief.id)
    assert final.status == "rejected"
    assert len(final.reviews) == 2, "a reviewer flipping a decision must leave a trace"
    assert final.reviews[0]["decision"] == "approved"
    assert final.reviews[0]["by"] == "zahid"


def test_decision_records_who_and_when(store):
    brief = store.put(mk())
    store.decide(brief.id, "approved", by="nuria")
    review = store.get(brief.id).reviews[0]
    assert review["by"] == "nuria"
    assert review["at"]


def test_deciding_an_unknown_brief_is_none(store):
    assert store.decide("nope", "approved", by="x") is None


def test_listing_filters_by_status_and_counts(store):
    a = store.put(mk(document_id="A"))
    store.put(mk(document_id="B"))
    store.decide(a.id, "approved", by="x")

    assert [b.document_id for b in store.list(status="pending")] == ["B"]
    assert store.counts() == {"total": 2, "pending": 1, "approved": 1, "rejected": 0}


def test_ids_cannot_escape_the_store(store):
    with pytest.raises(ValueError):
        store._path("../../etc/passwd")


def test_flags_surface_disagreement_and_objections(store):
    plain = mk()
    assert plain.disagreed is False
    assert plain.has_objections is False

    flagged = mk(
        verdict={"disagreed": True, "votes_for": ["ai-act"], "votes_against": ["employment"]},
        critique={"sound": False, "problems": ["overstates the obligation"], "severity": "serious"},
    )
    assert flagged.disagreed is True
    assert flagged.has_objections is True


# ----------------------------------------------------------------------- ui


def test_queue_lists_a_pending_brief(client, store):
    store.put(mk())
    r = client.get("/")
    assert r.status_code == 200
    assert "32026D2611" in r.text
    assert "Pending 1" in r.text


def test_empty_queue_says_so(client):
    assert "Nothing here" in client.get("/").text


def test_detail_shows_the_evidence_not_just_the_answer(client, store):
    brief = store.put(
        mk(
            verdict={
                "disagreed": True,
                "votes_for": ["ai-act"],
                "votes_against": ["employment"],
                "out_of_scope": ["cybersecurity"],
                "policy": "any",
            },
            critique={"sound": False, "problems": ["overstates it"], "severity": "minor"},
        )
    )
    text = client.get(f"/brief/{brief.id}").text

    assert "Providers must keep technical documentation" in text
    assert "ai-act" in text and "employment" in text  # the votes
    assert "cybersecurity" in text  # the abstention
    assert "overstates it" in text  # the critic
    assert "32026D2611" in text  # the citation


def test_unknown_brief_is_404(client):
    assert client.get("/brief/nope").status_code == 404


def test_approving_through_the_ui_records_the_reviewer(client, store):
    brief = store.put(mk())
    r = client.post(
        f"/brief/{brief.id}/decide",
        data={"decision": "approved", "reviewer": "zahid", "note": "fine"},
        follow_redirects=False,
    )
    assert r.status_code == 303

    after = store.get(brief.id)
    assert after.status == "approved"
    assert after.reviews[0]["by"] == "zahid"
    assert after.reviews[0]["note"] == "fine"


def test_rejecting_works_too(client, store):
    brief = store.put(mk())
    client.post(
        f"/brief/{brief.id}/decide",
        data={"decision": "rejected", "reviewer": "z", "reason": "not_relevant"},
    )
    after = store.get(brief.id)
    assert after.status == "rejected"
    assert after.reviews[0]["reason"] == "not_relevant"


def test_a_rejection_without_a_reason_is_refused(client, store):
    """The reason is what says whether the document or the brief was wrong."""
    brief = store.put(mk())
    r = client.post(f"/brief/{brief.id}/decide", data={"decision": "rejected", "reviewer": "z"})
    assert r.status_code == 400
    assert store.get(brief.id).status == "pending"


def test_an_unknown_decision_is_refused(client, store):
    brief = store.put(mk())
    r = client.post(f"/brief/{brief.id}/decide", data={"decision": "deleted", "reviewer": "z"})
    assert r.status_code == 400
    assert store.get(brief.id).status == "pending"


def test_brief_text_is_escaped_not_rendered(client, store):
    """A brief contains third-party text passed through a model. Rendering it
    as markup would put script injection one document away."""
    brief = store.put(mk(brief='<script>alert("xss")</script> and more'))
    text = client.get(f"/brief/{brief.id}").text
    assert "<script>alert" not in text
    assert "&lt;script&gt;" in text


def test_the_page_warns_when_no_token_is_configured(client, monkeypatch):
    monkeypatch.delenv("REGWATCH_APPROVAL_TOKEN", raising=False)
    assert "No access token is set" in client.get("/").text


def test_a_configured_token_is_enforced(store, monkeypatch):
    monkeypatch.setenv("REGWATCH_APPROVAL_TOKEN", "s3cret")
    c = TestClient(create_app(store))

    assert c.get("/").status_code == 401
    assert c.get("/?token=wrong").status_code == 401

    ok = c.get("/?token=s3cret")
    assert ok.status_code == 200
    # the cookie carries it afterwards
    assert c.get("/").status_code == 200


def test_decisions_are_refused_without_the_token(store, monkeypatch):
    monkeypatch.setenv("REGWATCH_APPROVAL_TOKEN", "s3cret")
    brief = store.put(mk())
    c = TestClient(create_app(store))

    r = c.post(f"/brief/{brief.id}/decide", data={"decision": "approved", "reviewer": "x"})
    assert r.status_code == 401
    assert store.get(brief.id).status == "pending", "an unauthorised approval must not land"


def test_healthz_reports_the_queue(client, store):
    store.put(mk())
    body = client.get("/healthz").json()
    assert body["ok"] is True
    assert body["pending"] == 1


@pytest.mark.parametrize("bad", ["../../etc/passwd", "a b", "%2e%2e", "x/y"])
def test_malformed_ids_are_404_not_500(store, bad):
    """These arrive from the URL bar. A 500 on user input is a bug."""
    c = TestClient(create_app(store), raise_server_exceptions=False)
    assert c.get(f"/brief/{bad}").status_code == 404
    assert (
        c.post(f"/brief/{bad}/decide", data={"decision": "approved", "reviewer": "z"}).status_code
        == 404
    )


def test_deciding_a_missing_brief_is_404(client):
    r = client.post("/brief/deadbeef/decide", data={"decision": "approved", "reviewer": "z"})
    assert r.status_code == 404
