"""The production eval's history, and the comparison that decides whether it failed.

A scheduled run of the golden set against the real model is only useful as a
time series: one number says little, a drop against last week says something.
So each run is stored, never overwritten, and compared with the one before it.

Two gates, and neither is a number made up here:

* **Accuracy** fails when the success rate on the tasks both runs share falls
  below the 95% Wilson interval around the previous run's rate at that n.
  Anything inside the interval is noise at this n, and not worth waking anyone.
* **Cost per document** fails when it rises by more than a margin the owner
  agreed. With no margin agreed it is reported but never gated.

Nothing here quotes or gates a rate while the golden set holds fewer than
`MIN_REAL_LABELS` real labels: placeholders, unsure answers and anything
without provenance do not count.

Stdlib only, so the workflow can count labels before it installs anything.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

from ..metrics import wilson_interval

#: Below this many scored real labels a rate is not quoted (docs/EVAL.md), so
#: nothing is run, stored or gated. The same figure as QUOTABLE_N in
#: scripts/run_evals.py.
MIN_REAL_LABELS = 20

#: Where each run's record goes in the raw bucket: one object per variant and
#: run, so the history is a series of files rather than one that is rewritten.
PREFIX = "eval-history"

SCHEMA = 1


# ------------------------------------------------------------------ labels


def is_real_label(task: dict[str, Any]) -> bool:
    """A decision a person made and that can be scored.

    Not a placeholder, not unsure (no grader can be fair to it), and with the
    provenance the labelling tools record, so a hand-typed task cannot pass
    for a label.
    """
    if "placeholder" in task.get("tags", []):
        return False
    if task.get("expected", {}).get("relevant") is None:
        return False
    return bool((task.get("provenance") or {}).get("labelled_by"))


@dataclass
class LabelStatus:
    path: str
    total: int
    real: int
    placeholders: int
    unsure: int
    profile: str | None
    sha256: str

    @property
    def ready(self) -> bool:
        return self.real >= MIN_REAL_LABELS

    def message(self) -> str:
        head = (
            f"Golden set {self.path} ({self.profile or 'no profile'}): {self.real} real labels, "
            f"{self.placeholders} placeholders, {self.unsure} unsure, {self.total} tasks."
        )
        if self.ready:
            return head + " Enough to run the production eval."
        return head + (
            f" The production eval needs at least {MIN_REAL_LABELS} real labels: "
            "nothing is run, quoted or gated until then."
        )


def label_status(path: str | Path) -> LabelStatus:
    p = Path(path)
    data = p.read_bytes()
    raw = json.loads(data.decode("utf-8"))
    tasks = raw["tasks"] if isinstance(raw, dict) else list(raw)
    return LabelStatus(
        path=str(path),
        total=len(tasks),
        real=sum(is_real_label(t) for t in tasks),
        placeholders=sum("placeholder" in t.get("tags", []) for t in tasks),
        unsure=sum(
            t.get("expected", {}).get("relevant") is None and "placeholder" not in t.get("tags", [])
            for t in tasks
        ),
        profile=raw.get("profile") if isinstance(raw, dict) else None,
        sha256=hashlib.sha256(data).hexdigest(),
    )


def real_only(path: str | Path) -> dict[str, Any]:
    """The golden set with only its real labels: what the eval scores."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    tasks = raw["tasks"] if isinstance(raw, dict) else list(raw)
    return {
        "version": raw.get("version", 1) if isinstance(raw, dict) else 1,
        "profile": raw.get("profile") if isinstance(raw, dict) else None,
        "tasks": [t for t in tasks if is_real_label(t)],
    }


# ------------------------------------------------------------------ records


def history_key(variant: str, generated_at: str, git_sha: str) -> str:
    """`eval-history/<variant>/<UTC stamp>-<sha>.json`. Keys sort by time."""
    stamp = datetime.fromisoformat(generated_at).strftime("%Y%m%dT%H%M%SZ")
    return f"{PREFIX}/{variant}/{stamp}-{git_sha[:7]}.json"


def history_record(
    payload: dict[str, Any],
    report: dict[str, Any],
    *,
    git_sha: str,
    mode: str,
    labels: LabelStatus,
) -> dict[str, Any]:
    """One variant's result, as stored: enough to re-cut it without a rerun."""
    return {
        "schema": SCHEMA,
        "generated_at": payload["generated_at"],
        "git_sha": git_sha,
        "mode": mode,
        "variant": report["variant"],
        "model": payload.get("model"),
        "model_ids": report.get("model_ids", []),
        "n": report["summary"]["n"],
        "golden": {"path": labels.path, "sha256": labels.sha256, "real_labels": labels.real},
        "summary": report["summary"],
        "success_rate_ci95": report.get("success_rate_ci95"),
        "failures": report.get("failures", {}),
        "breakdown": report.get("breakdown", {}),
        "outcomes": report["outcomes"],
        "spent": payload.get("spent"),
    }


# --------------------------------------------------------------- comparing


@dataclass
class Check:
    name: str
    ok: bool
    #: False when the check was reported but could not, or may not, fail the run.
    gated: bool
    detail: str


@dataclass
class Comparison:
    variant: str
    previous_key: str | None
    shared_n: int
    checks: list[Check] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        return any(c.gated and not c.ok for c in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "failed": self.failed}

    def lines(self) -> list[str]:
        out = []
        for c in self.checks:
            mark = "FAIL" if c.gated and not c.ok else ("PASS" if c.gated else "INFO")
            out.append(f"{mark}  {self.variant:<20} {c.name:<9} {c.detail}")
        return out


def compare(
    previous: dict[str, Any] | None,
    current: dict[str, Any],
    *,
    cost_margin: float | None,
    previous_key: str | None = None,
) -> Comparison:
    """Compare a run with the variant's previous one, on the tasks both scored.

    Only shared tasks are compared, so a golden set that grew between runs
    does not read as a change in the agent.
    """
    variant = current["variant"]
    if previous is None:
        note = "first record for this variant: nothing to compare with"
        return Comparison(
            variant,
            None,
            0,
            [Check("accuracy", True, False, note), Check("cost", True, False, note)],
        )

    before = {o["task_id"]: o for o in previous.get("outcomes", [])}
    now = {o["task_id"]: o for o in current.get("outcomes", [])}
    shared = sorted(before.keys() & now.keys())
    n = len(shared)
    result = Comparison(variant, previous_key, n)
    if n < MIN_REAL_LABELS:
        note = (
            f"only {n} tasks in common with the previous run; below {MIN_REAL_LABELS} "
            "nothing is compared"
        )
        result.checks = [Check("accuracy", True, False, note), Check("cost", True, False, note)]
        return result

    passed_before = sum(bool(before[t]["passed"]) for t in shared)
    passed_now = sum(bool(now[t]["passed"]) for t in shared)
    rate_before, rate_now = passed_before / n, passed_now / n
    floor, _ = wilson_interval(passed_before, n)
    result.checks.append(
        Check(
            "accuracy",
            rate_now >= floor,
            True,
            f"{rate_now:.1%} (n={n}) against {rate_before:.1%} before; "
            f"noise floor {floor:.1%}, the low end of the previous rate's 95% interval",
        )
    )

    cost_before = mean(float(before[t].get("cost_usd", 0.0)) for t in shared)
    cost_now = mean(float(now[t].get("cost_usd", 0.0)) for t in shared)
    if cost_before <= 0:
        result.checks.append(
            Check("cost", True, False, "the previous run recorded no cost; nothing to compare")
        )
        return result
    rise = cost_now / cost_before - 1
    text = f"${cost_now:.5f}/doc against ${cost_before:.5f} before ({rise:+.1%})"
    if cost_margin is None:
        result.checks.append(
            Check("cost", True, False, text + "; not gated: no margin has been agreed")
        )
    else:
        result.checks.append(
            Check("cost", rise <= cost_margin, True, text + f"; margin {cost_margin:+.0%}")
        )
    return result


# ---------------------------------------------------------------------- S3


def latest_key(s3: Any, bucket: str, variant: str) -> str | None:
    """The newest record for a variant, or None. Keys sort by time."""
    prefix = f"{PREFIX}/{variant}/"
    newest: str | None = None
    token: str | None = None
    while True:
        kwargs: dict[str, Any] = {"Bucket": bucket, "Prefix": prefix}
        if token:
            kwargs["ContinuationToken"] = token
        page = s3.list_objects_v2(**kwargs)
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith(".json") and (newest is None or key > newest):
                newest = key
        token = page.get("NextContinuationToken") if page.get("IsTruncated") else None
        if not token:
            return newest


def read_record(s3: Any, bucket: str, key: str) -> dict[str, Any]:
    body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    return json.loads(body.decode("utf-8"))


def write_record(s3: Any, bucket: str, key: str, record: dict[str, Any]) -> None:
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=json.dumps(record, indent=2).encode("utf-8"),
        ContentType="application/json",
    )


def redact(text: str, account: str | None) -> str:
    """Keep the account id out of anything that reaches a public log."""
    return text.replace(account, "<account>") if account else text
