"""The production eval: label guard, the comparison gates, and the history in S3.

Every golden set here is built in the test, from tasks that are obviously fake.
Nothing reads or writes the real golden set.
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest

from regwatch.evals import history
from regwatch.evals.history import compare, history_key, is_real_label, label_status
from regwatch.metrics import wilson_interval

ROOT = Path(__file__).resolve().parents[1]
ACCOUNT = "123456789012"


def task(i: int, *, relevant=True, placeholder=False, labelled_by="owner") -> dict:
    t = {
        "id": f"test-doc-{i}",
        "tags": ["test"] + (["placeholder"] if placeholder else []),
        "input": {"document_id": f"TEST-{i}", "title": f"Test document {i}"},
        "expected": {"relevant": relevant},
        "grader": "relevance_decision",
    }
    if labelled_by:
        t["provenance"] = {"labelled_by": labelled_by, "profile": "lexflow-ai"}
    return t


def golden(tmp_path: Path, tasks: list[dict]) -> Path:
    path = tmp_path / "relevance.json"
    path.write_text(json.dumps({"version": 1, "profile": "lexflow-ai", "tasks": tasks}))
    return path


def record(variant: str, passed: list[bool], cost: float = 0.0016) -> dict:
    return {
        "variant": variant,
        "outcomes": [
            {"task_id": f"test-doc-{i}", "passed": p, "cost_usd": cost}
            for i, p in enumerate(passed)
        ],
    }


# ------------------------------------------------------------------ labels


def test_only_scored_labels_a_person_made_count():
    assert is_real_label(task(1))
    assert is_real_label(task(2, relevant=False))
    assert not is_real_label(task(3, placeholder=True))
    assert not is_real_label(task(4, relevant=None)), "unsure is not scored"
    assert not is_real_label(task(5, labelled_by=None)), "no provenance, no label"


def test_label_status_counts_and_needs_twenty(tmp_path):
    tasks = [task(i) for i in range(19)] + [task(99, placeholder=True), task(98, relevant=None)]
    status = label_status(golden(tmp_path, tasks))
    assert (status.real, status.placeholders, status.unsure, status.total) == (19, 1, 1, 21)
    assert not status.ready
    assert "at least 20 real labels" in status.message()
    tasks.append(task(19))
    assert label_status(golden(tmp_path, tasks)).ready


def test_the_repository_golden_set_is_not_ready_yet():
    """Until the owner's labels are merged this must stay False, so the
    scheduled workflow runs nothing."""
    assert not label_status(ROOT / "evals" / "golden" / "relevance.json").ready


# ------------------------------------------------------------------- noise


def test_wilson_interval_matches_the_textbook_values():
    lo, hi = wilson_interval(17, 20)
    assert (round(lo, 3), round(hi, 3)) == (0.640, 0.948)
    assert wilson_interval(20, 20)[1] == 1.0
    assert wilson_interval(0, 0) == (0.0, 1.0)


# --------------------------------------------------------------- compare


def test_first_run_is_recorded_and_not_gated():
    result = compare(None, record("specialists", [True] * 20), cost_margin=0.25)
    assert not result.failed
    assert all(not c.gated for c in result.checks)


def test_a_drop_inside_the_noise_passes():
    before = record("specialists", [True] * 17 + [False] * 3)  # 85%, floor 64.0%
    now = record("specialists", [True] * 13 + [False] * 7)  # 65%
    assert not compare(before, now, cost_margin=None).failed


def test_a_drop_beyond_the_noise_fails():
    before = record("specialists", [True] * 17 + [False] * 3)
    now = record("specialists", [True] * 12 + [False] * 8)  # 60% < 64.0%
    result = compare(before, now, cost_margin=None)
    assert result.failed
    assert "noise floor 64.0%" in result.checks[0].detail


def test_only_tasks_both_runs_scored_are_compared():
    before = record("specialists", [True] * 20)
    now = record("specialists", [True] * 20 + [False] * 10)  # ten new tasks, all failing
    result = compare(before, now, cost_margin=None)
    assert result.shared_n == 20
    assert not result.failed


def test_too_few_shared_tasks_are_not_compared():
    before = record("specialists", [True] * 20)
    now = {"variant": "specialists", "outcomes": [{"task_id": "other", "passed": False}]}
    result = compare(before, now, cost_margin=0.1)
    assert not result.failed
    assert "nothing is compared" in result.checks[0].detail


def test_cost_without_an_agreed_margin_is_reported_never_gated():
    before = record("specialists", [True] * 20, cost=0.0016)
    now = record("specialists", [True] * 20, cost=0.0160)  # ten times
    result = compare(before, now, cost_margin=None)
    assert not result.failed
    assert "no margin has been agreed" in result.checks[1].detail


def test_cost_over_the_margin_fails_and_under_it_passes():
    before = record("specialists", [True] * 20, cost=0.0016)
    assert compare(before, record("specialists", [True] * 20, cost=0.0021), cost_margin=0.25).failed
    assert not compare(
        before, record("specialists", [True] * 20, cost=0.0019), cost_margin=0.25
    ).failed


def test_history_keys_sort_by_time_and_name_the_commit():
    key = history_key("specialists", "2026-12-21T05:23:09.5+00:00", "abcdef1234")
    assert key == "eval-history/specialists/20261221T052309Z-abcdef1.json"
    assert history_key("x", "2026-12-21T05:23:09+00:00", "a") < history_key(
        "x", "2027-01-04T05:23:09+00:00", "a"
    )


def test_redact_removes_the_account_id():
    text = f"arn:aws:s3:::regwatch-dev-raw-{ACCOUNT}/eval-history/x.json"
    assert ACCOUNT not in history.redact(text, ACCOUNT)


# ------------------------------------------------------------ the script


class FakeS3:
    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def list_objects_v2(self, *, Bucket, Prefix, ContinuationToken=None):  # noqa: N803
        keys = sorted(k for k in self.objects if k.startswith(Prefix))
        return {"Contents": [{"Key": k} for k in keys], "IsTruncated": False}

    def get_object(self, *, Bucket, Key):  # noqa: N803
        return {"Body": io.BytesIO(self.objects[Key])}

    def put_object(self, *, Bucket, Key, Body, ContentType):  # noqa: N803
        assert Bucket == f"regwatch-dev-raw-{ACCOUNT}"
        self.objects[Key] = Body


class FakeSession:
    s3 = FakeS3()

    def __init__(self, region_name=None):
        pass

    def client(self, name):
        if name == "sts":
            return type("STS", (), {"get_caller_identity": lambda self: {"Account": ACCOUNT}})()
        return FakeSession.s3


def load_script():
    spec = importlib.util.spec_from_file_location("eval_live", ROOT / "scripts" / "eval_live.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_run_evals(passed: list[bool], cost: float):
    """Stands in for scripts/run_evals.py: writes the report it would write."""

    def run(cmd, account):
        out = Path(cmd[cmd.index("--out") + 1])
        tasks = json.loads(Path(cmd[cmd.index("--golden") + 1]).read_text())["tasks"]
        assert all(is_real_label(t) for t in tasks), "only real labels reach the harness"
        assert cmd[cmd.index("--variants") + 1] == "specialists"
        outcomes = [
            {"task_id": t["id"], "passed": p, "cost_usd": cost}
            for t, p in zip(tasks, passed, strict=True)
        ]
        n, ok = len(outcomes), sum(passed)
        report = {
            "variant": "specialists",
            "summary": {
                "n": n,
                "success_rate": ok / n,
                "cost_mean_usd": cost,
                "latency_p50_ms": 1200.0,
            },
            "success_rate_ci95": list(wilson_interval(ok, n)),
            "model_ids": ["claude-haiku-4-5-20251001"],
            "outcomes": outcomes,
        }
        payload = {
            "generated_at": f"2026-12-2{len(FakeSession.s3.objects)}T05:23:00+00:00",
            "model": "claude-haiku-4-5",
            "spent": {"usd": cost * n},
            "reports": [report],
        }
        (out / "latest.json").write_text(json.dumps(payload))
        return 0

    return run


def test_the_script_runs_nothing_below_twenty_labels(tmp_path, monkeypatch, capsys):
    script = load_script()
    monkeypatch.setattr(script, "run_evals", lambda *a: pytest.fail("must not run"))
    path = golden(tmp_path, [task(i) for i in range(19)] + [task(99, placeholder=True)])
    assert script.main(["--golden", str(path), "--mode", "weekly"]) == 0
    assert "nothing is run, quoted or gated" in capsys.readouterr().out


def test_the_script_stores_each_run_and_fails_a_real_drop(tmp_path, monkeypatch, capsys):
    import boto3

    script = load_script()
    FakeSession.s3 = FakeS3()
    monkeypatch.setattr(boto3, "Session", FakeSession)
    tasks = [task(i) for i in range(20)] + [task(99, placeholder=True)]
    path = golden(tmp_path, tasks)
    argv = ["--golden", str(path), "--mode", "weekly", "--out", str(tmp_path / "out")]

    monkeypatch.setattr(script, "run_evals", fake_run_evals([True] * 17 + [False] * 3, 0.0016))
    assert script.main(argv) == 0, "a first run has nothing to fail against"
    monkeypatch.setattr(script, "run_evals", fake_run_evals([True] * 12 + [False] * 8, 0.0016))
    assert script.main(argv) == 1, "60% against 85% at n=20 is beyond the noise"

    keys = sorted(FakeSession.s3.objects)
    assert len(keys) == 2 and all(k.startswith("eval-history/specialists/") for k in keys)
    latest = json.loads(FakeSession.s3.objects[keys[-1]])
    assert latest["previous_key"] == keys[0]
    assert latest["model_ids"] == ["claude-haiku-4-5-20251001"]
    assert latest["golden"]["real_labels"] == 20
    assert latest["comparison"]["failed"] is True

    out = capsys.readouterr().out
    assert ACCOUNT not in out
    assert ACCOUNT not in (tmp_path / "out" / "summary.json").read_text()


def test_the_harness_output_reaches_the_log_without_the_account_id(capsys):
    script = load_script()
    leak = f"AccessDenied on arn:aws:s3:::regwatch-dev-raw-{ACCOUNT}/raw/boe/x"
    code = script.run_evals([sys.executable, "-c", f"print({leak!r})"], ACCOUNT)
    out = capsys.readouterr().out
    assert code == 0
    assert ACCOUNT not in out and "regwatch-dev-raw-<account>" in out


def test_a_variant_that_did_not_complete_fails_the_run(tmp_path, monkeypatch):
    import boto3

    script = load_script()
    FakeSession.s3 = FakeS3()
    monkeypatch.setattr(boto3, "Session", FakeSession)
    path = golden(tmp_path, [task(i) for i in range(20)])

    def stopped(cmd, account):
        out = Path(cmd[cmd.index("--out") + 1])
        payload = {"generated_at": "2026-12-21T05:23:00+00:00", "reports": []}
        (out / "latest.json").write_text(json.dumps(payload))
        return 0

    monkeypatch.setattr(script, "run_evals", stopped)
    assert script.main(["--golden", str(path), "--out", str(tmp_path / "out")]) == 1
    assert FakeSession.s3.objects == {}
