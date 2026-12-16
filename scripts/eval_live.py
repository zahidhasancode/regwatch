#!/usr/bin/env python3
"""The scheduled production eval: the owner's golden set against the real model.

    python scripts/eval_live.py --check-labels             # count real labels; run nothing
    python scripts/eval_live.py --mode weekly              # the production configuration
    python scripts/eval_live.py --mode monthly             # every variant
    python scripts/eval_live.py --mode weekly --cost-margin 0.25

Run by .github/workflows/eval-live.yml. It refuses to run, quote or gate
anything while the golden set holds fewer than 20 real labels, and says so and
exits 0, so the workflow is safe to merge before the labels exist.

With enough labels it runs `scripts/run_evals.py --agent real` on the real
labels only, reading documents from the raw bucket, and stores each variant's
result at s3://<raw bucket>/eval-history/<variant>/<UTC stamp>-<sha>.json. It
then compares the result with that variant's previous one
(src/regwatch/evals/history.py says how) and fails if accuracy dropped by more
than the noise at that n, or cost per document rose by more than
--cost-margin. With no margin given, cost is reported and never gated.

Exits 0 when nothing regressed or nothing ran, 1 when a gate failed or a
variant did not complete, and 2 when AWS could not be reached. The account id
is never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from regwatch.evals.history import (  # noqa: E402
    MIN_REAL_LABELS,
    compare,
    history_key,
    history_record,
    label_status,
    latest_key,
    read_record,
    real_only,
    redact,
    write_record,
)

#: What each mode runs. Weekly is the configuration production runs, and only
#: that, to keep the weekly run cheap; monthly is every variant the harness
#: knows (None: run_evals' own default, which names any it has to skip).
MODES: dict[str, list[str] | None] = {"weekly": ["specialists"], "monthly": None}


def git_sha() -> str:
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def set_output(name: str, value: str) -> None:
    """A step output for the workflow, when run inside GitHub Actions."""
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(f"{name}={value}\n")


def summary(lines: list[str]) -> None:
    """Append to the run's summary page, when run inside GitHub Actions."""
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")


def run_evals(cmd: list[str], account: str) -> int:
    """Run the harness, streaming its output with the account id taken out."""
    proc = subprocess.Popen(
        cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(redact(line, account), end="", flush=True)
    return proc.wait()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--golden", default="evals/golden/relevance.json")
    ap.add_argument("--check-labels", action="store_true", help="count real labels and stop")
    ap.add_argument("--mode", choices=sorted(MODES), default="weekly")
    ap.add_argument(
        "--cost-margin",
        type=float,
        default=None,
        metavar="FRACTION",
        help="fail if cost per document rises by more than this (0.25 = 25%%, the "
        "margin eval-live.yml passes); unset: report the change, never fail on it",
    )
    ap.add_argument(
        "--spend-cap",
        type=float,
        default=2.0,
        metavar="USD",
        help="stop the run before any call once this much is spent (run_evals' own default)",
    )
    ap.add_argument("--model", default="claude-haiku-4-5", help="as scripts/run_evals.py")
    ap.add_argument("--region", default=os.environ.get("AWS_REGION", "eu-south-2"))
    ap.add_argument("--prefix", default="regwatch-dev", help="name_prefix-environment in Terraform")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "eval-live")
    args = ap.parse_args(argv)

    golden_path = Path(args.golden)
    if not golden_path.is_absolute():
        golden_path = ROOT / golden_path
    labels = label_status(golden_path)
    labels.path = args.golden  # as given: no runner paths in the log
    print(labels.message(), flush=True)
    set_output("ready", "true" if labels.ready else "false")
    if not labels.ready:
        summary(
            [
                "## Production eval: not run",
                "",
                f"{labels.real} real labels; at least {MIN_REAL_LABELS} are needed. "
                "Nothing was run, quoted or gated.",
            ]
        )
        return 0
    if args.check_labels:
        return 0

    import boto3
    from botocore.exceptions import BotoCoreError, ClientError

    session = boto3.Session(region_name=args.region)
    try:
        account = session.client("sts").get_caller_identity()["Account"]
    except (BotoCoreError, ClientError) as exc:
        print(f"cannot reach AWS: {exc}", file=sys.stderr)
        return 2
    bucket = f"{args.prefix}-raw-{account}"
    s3 = session.client("s3")
    sha = git_sha()

    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        golden = Path(tmp) / "golden.real.json"
        golden.write_text(json.dumps(real_only(golden_path)), encoding="utf-8")
        variants = MODES[args.mode]
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "run_evals.py"),
            "--agent",
            "real",
            "--golden",
            str(golden),
            "--s3",
            bucket,
            "--model",
            args.model,
            "--spend-cap",
            str(args.spend_cap),
            "--out",
            tmp,
        ]
        if variants:
            cmd += ["--variants", ",".join(variants)]
        code = run_evals(cmd, account)
        latest = Path(tmp) / "latest.json"
        if code != 0 or not latest.exists():
            print(f"FAIL  run_evals exited {code} without a report", file=sys.stderr)
            return 1
        payload = json.loads(latest.read_text(encoding="utf-8"))

    if variants is None:
        from regwatch.evals.real_agent import default_variants

        variants, _ = default_variants()
    reports = {r["variant"]: r for r in payload["reports"]}
    missing = [v for v in variants if v not in reports]

    results = []
    lines: list[str] = []
    for variant in variants:
        if variant not in reports:
            continue
        record = history_record(
            payload, reports[variant], git_sha=sha, mode=args.mode, labels=labels
        )
        prev_key = latest_key(s3, bucket, variant)
        previous = read_record(s3, bucket, prev_key) if prev_key else None
        result = compare(previous, record, cost_margin=args.cost_margin, previous_key=prev_key)
        record["previous_key"] = prev_key
        record["comparison"] = result.to_dict()
        key = history_key(variant, record["generated_at"], sha)
        write_record(s3, bucket, key, record)
        results.append(result)
        s = record["summary"]
        lo, hi = record["success_rate_ci95"] or (0, 0)
        lines.append(
            f"{variant}: {s['success_rate']:.1%} (n={s['n']}, 95% interval {lo:.0%}-{hi:.0%}), "
            f"${s['cost_mean_usd']:.5f}/doc, p50 {s['latency_p50_ms'] / 1000:.1f} s, "
            f"on {', '.join(record['model_ids']) or '?'}; stored at {key}"
        )
        lines.extend(result.lines())

    for v in missing:
        lines.append(f"FAIL  {v:<20} did not complete (spend cap, or a missing extra)")
    failed = bool(missing) or any(r.failed for r in results)

    print()
    for line in lines:
        print(redact(line, account))
    (args.out / "summary.json").write_text(
        redact(
            json.dumps(
                {
                    "mode": args.mode,
                    "git_sha": sha,
                    "generated_at": payload["generated_at"],
                    "spent": payload.get("spent"),
                    "missing": missing,
                    "comparisons": [r.to_dict() for r in results],
                    "failed": failed,
                },
                indent=2,
            ),
            account,
        ),
        encoding="utf-8",
    )
    summary(
        [f"## Production eval ({args.mode}): {'FAILED' if failed else 'passed'}", ""]
        + [f"- {redact(line, account)}" for line in lines]
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
