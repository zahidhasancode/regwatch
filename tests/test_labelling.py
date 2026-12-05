from datetime import date

import pytest

from regwatch.evals.harness import load_tasks
from regwatch.evals.labelling import (
    GoldenSet,
    Label,
    article_choices,
    parse_picks,
    pending_documents,
)
from regwatch.sources.extract import chunk_document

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


def test_relevant_citations_are_kept_for_a_relevant_label_only(tmp_path):
    g = mk_golden(tmp_path)
    picks = ["a Article 2", "a Article 5"]
    add(g, "a", True, must_cite="a", relevant_citations=picks)
    add(g, "b", False, relevant_citations=["b Article 1"])
    add(g, "c", True)

    assert g.by_doc_id()["a"]["expected"]["relevant_citations"] == picks
    assert "relevant_citations" not in g.by_doc_id()["b"]["expected"]
    assert "relevant_citations" not in g.by_doc_id()["c"]["expected"]
    g.save()
    assert load_tasks(g.path), "still loadable by the eval harness"


@pytest.mark.parametrize(
    ("answer", "picks"),
    [("", []), ("2", [2]), ("2, 4-6", [2, 4, 5, 6]), ("3,1,3", [3, 1]), ("1-1", [1])],
)
def test_picks_are_numbers_and_ranges_in_the_order_given(answer, picks):
    assert parse_picks(answer, 6) == picks


@pytest.mark.parametrize("answer", ["0", "7", "x", "2-", "5-3", "1;2"])
def test_a_pick_outside_the_list_or_not_a_number_is_refused(answer):
    with pytest.raises(ValueError):
        parse_picks(answer, 6)


def test_article_choices_name_each_heading_once_in_order():
    body = "Long paragraph. " * 300
    html = (
        "<p>Intro.</p><p>Article 1</p><p>Short.</p>"
        f"<p>Article 2</p><p>{body}</p><p>{body}</p><p>Article 3</p><p>End.</p>"
    )
    _, chunks = chunk_document(html.encode(), doc_id="X", max_chars=2000)
    assert len(chunks) > 4, "article 2 is cut into pieces"
    assert article_choices(chunks) == ["Preamble", "Article 1", "Article 2", "Article 3"]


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


# ------------------------------------------------------------ profile guard


def test_a_file_holding_another_profiles_labels_is_refused(tmp_path):
    """On 2026-12-05 a sitting was nearly run against the wrong profile."""
    import pytest

    from regwatch.evals.labelling import ProfileMismatch

    g = mk_golden(tmp_path)
    add(g, "a", True)
    g.save()
    with pytest.raises(ProfileMismatch):
        GoldenSet.load(tmp_path / "g.json", profile_id="another-company")


def test_a_file_of_placeholders_can_be_claimed_by_any_profile(tmp_path):
    import json

    path = tmp_path / "g.json"
    path.write_text(
        json.dumps({"tasks": [{"id": "p", "tags": ["placeholder"], "input": {}, "expected": {}}]})
    )
    assert GoldenSet.load(path, profile_id="lexflow-ai").profile_id == "lexflow-ai"


def test_saving_keeps_the_files_comment(tmp_path):
    import json

    path = tmp_path / "g.json"
    path.write_text(json.dumps({"_comment": ["why this file exists"], "tasks": []}))
    g = GoldenSet.load(path, profile_id="p")
    add(g, "a", True)
    g.save()
    assert json.loads(path.read_text())["_comment"] == ["why this file exists"]


# --------------------------------------------------------- two writers


def test_record_does_not_erase_another_writers_labels(tmp_path):
    """The labeller and the approval queue write one file. Each used to save
    its own in-memory copy whole, so the second to save erased the first."""
    labeller = mk_golden(tmp_path)
    queue = mk_golden(tmp_path)  # loaded before either writes, like two processes

    labeller.record(**_kw("from-labeller", True))
    queue.record(**_kw("from-queue", False))
    labeller.record(**_kw("labeller-again", False))

    final = GoldenSet.load(tmp_path / "g.json", profile_id="test-profile")
    assert set(final.by_doc_id()) == {"from-labeller", "from-queue", "labeller-again"}


def test_provenance_names_profile_version_sha_and_origin(tmp_path):
    g = mk_golden(tmp_path)
    g.record(
        **_kw(
            "a",
            True,
            labelled_by="zahid",
            profile_version=2,
            origin="label.py",
            extra={"queue": {"seed": 7, "position": 3}},
        )
    )
    p = g.by_doc_id()["a"]["provenance"]
    assert p["labelled_by"] == "zahid"
    assert p["profile"] == "test-profile"
    assert p["profile_version"] == 2
    assert p["sha256"] == "a" * 64
    assert p["origin"] == "label.py"
    assert p["queue"] == {"seed": 7, "position": 3}


def _kw(doc_id, relevant, **label_kw):
    return dict(
        doc_id=doc_id,
        title=f"Title {doc_id}",
        published="2026-11-25",
        source="boe",
        language="spa",
        profile=PROFILE,
        label=Label(doc_id=doc_id, relevant=relevant, **label_kw),
        sha256="a" * 64,
    )


# ------------------------------------------------------------- run queue


def _decisions(kept=3, dropped=20, company="lexflow-ai"):
    rows = []
    for i in range(kept):
        rows.append(
            {
                "company": company,
                "document_id": f"K{i:03d}",
                "source": "boe",
                "title": f"kept {i}",
                "published": "2026-12-01",
                "outcome": "not_relevant" if i % 2 else "awaiting_approval",
                "triage": {"maybe_relevant": True, "why": "AGENT REASON"},
                "brief": "AGENT BRIEF",
                "verdict": {"relevant": True},
            }
        )
    for i in range(dropped):
        rows.append(
            {
                "company": company,
                "document_id": f"D{i:03d}",
                "source": "boe",
                "title": f"dropped {i}",
                "published": "2026-12-01",
                "outcome": "triaged_out",
                "triage": {"maybe_relevant": False, "why": "AGENT REASON"},
            }
        )
    return rows


def test_queue_never_carries_the_agents_decision():
    from regwatch.evals.labelling import QUEUE_FIELDS, run_queue

    for item in run_queue(_decisions(), profile_id="lexflow-ai", seed=1):
        assert set(item) <= {*QUEUE_FIELDS, "position"}
        assert "AGENT" not in repr(item)


def test_every_kept_document_is_in_the_first_block_mixed_with_an_equal_sample():
    from regwatch.evals.labelling import run_queue

    queue = run_queue(_decisions(kept=3, dropped=20), profile_id="lexflow-ai", seed=1)
    ids = [q["doc_id"] for q in queue]
    assert len(ids) == 23 and len(set(ids)) == 23
    first = ids[:6]
    assert sum(i.startswith("K") for i in first) == 3
    assert sum(i.startswith("D") for i in first) == 3
    assert [q["position"] for q in queue] == list(range(1, 24))


def test_kept_documents_are_not_simply_put_first():
    """Position must not reveal the decision: across seeds, a dropped
    document lands in the first slot some of the time."""
    from regwatch.evals.labelling import run_queue

    firsts = {
        run_queue(_decisions(), profile_id="lexflow-ai", seed=s)[0]["doc_id"][0] for s in range(40)
    }
    assert firsts == {"K", "D"}


def test_queue_is_reproducible_from_the_seed_and_changes_with_it():
    from regwatch.evals.labelling import run_queue

    def order(seed):
        return [q["doc_id"] for q in run_queue(_decisions(), profile_id="lexflow-ai", seed=seed)]

    assert order(20261205) == order(20261205)
    assert order(20261205) != order(1)


def test_queue_refuses_a_run_for_another_profile():
    import pytest

    from regwatch.evals.labelling import run_queue

    with pytest.raises(ValueError):
        run_queue(_decisions(company="spanish-software-sme"), profile_id="lexflow-ai")


def test_a_re_decided_document_keeps_its_last_record(tmp_path):
    import json

    from regwatch.evals.labelling import read_decisions

    path = tmp_path / "decisions.jsonl"
    rows = [
        {"document_id": "A", "outcome": "triaged_out"},
        {"document_id": "A", "outcome": "not_relevant"},
        {"document_id": "B", "outcome": "triaged_out"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    got = {d["document_id"]: d["outcome"] for d in read_decisions(path)}
    assert got == {"A": "not_relevant", "B": "triaged_out"}


def test_pending_in_order_keeps_order_drops_decided_keeps_unsure(tmp_path):
    from regwatch.evals.labelling import pending_in_order

    g = mk_golden(tmp_path)
    add(g, "b", True)
    add(g, "c", None)
    queue = [{"doc_id": d, "position": i} for i, d in enumerate("abcd", start=1)]
    assert [q["doc_id"] for q in pending_in_order(queue, g)] == ["a", "c", "d"]
