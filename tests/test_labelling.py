from datetime import date

from regwatch.evals.harness import load_tasks
from regwatch.evals.labelling import GoldenSet, Label, pending_documents

PROFILE = {"sector": "software", "size": "sme", "country": "ES", "uses_ai": True}


def mk_golden(tmp_path):
    return GoldenSet.load(tmp_path / "g.json", profile_id="test-profile")


def add(golden, doc_id, relevant, **kw):
    return golden.upsert(
        doc_id=doc_id,
        title=kw.pop("title", f"Title {doc_id}"),
        published=kw.pop("published", date(2026, 11, 25)),
        source="eur-lex",
        language="eng",
        profile=PROFILE,
        label=Label(doc_id=doc_id, relevant=relevant, **kw),
        sha256="a" * 64,
    )


def test_upsert_adds_then_replaces_and_keeps_history(tmp_path):
    g = mk_golden(tmp_path)
    assert add(g, "32026R0001", True, reason="AI provider duties") == "added"
    assert add(g, "32026R0001", False, reason="changed my mind") == "replaced"

    assert len(g.tasks) == 1
    task = g.tasks[0]
    assert task["expected"]["relevant"] is False
    assert task["provenance"]["reason"] == "changed my mind"
    assert len(task["history"]) == 1
    assert task["history"][0]["expected"]["relevant"] is True


def test_counts_split_relevant_not_and_unsure(tmp_path):
    g = mk_golden(tmp_path)
    add(g, "a", True)
    add(g, "b", False)
    add(g, "c", None)

    assert g.counts() == {"total": 3, "relevant": 1, "not_relevant": 1, "unsure": 1}
    assert g.unsure_ids() == ["c"]


def test_relevant_task_gets_a_citation_grader(tmp_path):
    g = mk_golden(tmp_path)
    add(g, "a", True, must_cite="32026R0001")
    add(g, "b", False)

    relevant = g.by_doc_id()["a"]
    not_relevant = g.by_doc_id()["b"]
    assert relevant["grader"] == {"all_of": ["relevance_decision", "cites_sources"]}
    assert relevant["expected"]["must_cite"] == "32026R0001"
    assert not_relevant["grader"] == "relevance_decision"
    assert "must_cite" not in not_relevant["expected"]


def test_unsure_is_tagged_so_it_can_be_excluded(tmp_path):
    g = mk_golden(tmp_path)
    add(g, "a", None)
    assert "unsure" in g.by_doc_id()["a"]["tags"]


def test_provenance_is_recorded(tmp_path):
    g = mk_golden(tmp_path)
    add(g, "a", True, labelled_by="zahid", seconds_spent=42.0)
    p = g.by_doc_id()["a"]["provenance"]
    assert p["labelled_by"] == "zahid"
    assert p["profile"] == "test-profile"
    assert p["seconds_spent"] == 42.0
    assert p["labelled_at"]


def test_save_and_reload_round_trips(tmp_path):
    g = mk_golden(tmp_path)
    add(g, "a", True)
    add(g, "b", False)
    g.save()

    reloaded = GoldenSet.load(tmp_path / "g.json", profile_id="test-profile")
    assert reloaded.counts()["total"] == 2
    assert reloaded.by_doc_id()["a"]["expected"]["relevant"] is True


def test_saved_file_is_loadable_by_the_eval_harness(tmp_path):
    """The labeller and the harness must agree on the format, or an hour of
    labelling produces a file the harness cannot read."""
    g = mk_golden(tmp_path)
    add(g, "32026R0001", True, must_cite="32026R0001")
    add(g, "32026R0002", False)
    g.save()

    tasks = load_tasks(tmp_path / "g.json")
    assert len(tasks) == 2
    assert {t.id for t in tasks} == {"eur-lex-32026R0001", "eur-lex-32026R0002"}
    assert tasks[0].input["document_id"] == "32026R0001"
    assert tasks[0].expected["relevant"] is True


def test_save_is_atomic_and_leaves_no_temp_file(tmp_path):
    g = mk_golden(tmp_path)
    add(g, "a", True)
    g.save()
    assert (tmp_path / "g.json").exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_pending_excludes_labelled_but_returns_unsure(tmp_path):
    g = mk_golden(tmp_path)
    add(g, "decided", True)
    add(g, "unsure-one", None)

    candidates = [
        {"doc_id": "decided", "published": "2026-11-01"},
        {"doc_id": "unsure-one", "published": "2026-11-02"},
        {"doc_id": "fresh", "published": "2026-11-03"},
    ]
    ids = [c["doc_id"] for c in pending_documents(candidates, g)]
    assert ids == ["fresh", "unsure-one"]  # newest first, decided excluded


def test_relabel_returns_everything(tmp_path):
    g = mk_golden(tmp_path)
    add(g, "decided", True)
    candidates = [{"doc_id": "decided", "published": "2026-11-01"}]
    assert len(pending_documents(candidates, g, relabel=True)) == 1


def test_loading_a_missing_file_starts_empty(tmp_path):
    g = GoldenSet.load(tmp_path / "nope.json", profile_id="p")
    assert g.tasks == []
    assert g.counts()["total"] == 0
