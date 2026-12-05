#!/usr/bin/env python3
"""Check the deployed stack end to end. Run after every `terraform apply`.

    python scripts/smoke.py                          # every check
    python scripts/smoke.py --only s3,dlq,alarms     # a subset
    python scripts/smoke.py --json reports/smoke.json

Checks S3, the work queue and its dead-letter queue, the crawl schedule, the
alarms, the crawler Lambda and one real agent run, against the real resources.
The agent run costs real money, capped by --agent-cap. Each prints PASS or
FAIL with its measured latency. Exits 1 if any check failed, and 2 if it could
not reach AWS at all. What each check does, and why it is safe to run against
production, is in src/regwatch/smoke.py.

Credentials come from the usual AWS chain: AWS_PROFILE (also read from .env)
on a laptop, the OIDC-assumed role in CI. The account id is never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from regwatch.smoke import CHECKS, AgentSmoke, Clients, Stack, run  # noqa: E402

# The crawler's own timeout (var.lambda_timeout_s), plus a margin, so a slow
# crawl is reported by the function rather than cut off by the client.
INVOKE_TIMEOUT_S = 300 + 30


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


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--region", default=os.environ.get("AWS_REGION", "eu-south-2"))
    ap.add_argument("--prefix", default="regwatch-dev", help="name_prefix-environment in Terraform")
    ap.add_argument("--only", help=f"comma-separated subset of: {','.join(CHECKS)}")
    ap.add_argument("--json", type=Path, help="also write the results here")
    ap.add_argument(
        "--canary-timeout",
        type=float,
        default=120.0,
        help="seconds to wait for the crawler to acknowledge the queue canary",
    )
    ap.add_argument(
        "--crawl-days",
        type=int,
        default=10,
        help="window for the crawler check; 10 is the schedule's own (var.crawl_days)",
    )
    ap.add_argument(
        "--agent-doc",
        help="document for the agent check; default: the one the crawler check confirmed",
    )
    ap.add_argument(
        "--agent-cap",
        type=float,
        default=0.05,
        help="USD ceiling for the agent run; reaching it fails the check",
    )
    ap.add_argument("--agent-model", default="claude-haiku-4-5", help="as scripts/run_agent.py")
    ap.add_argument("--profile", type=Path, default=ROOT / "evals" / "profiles" / "lexflow-ai.json")
    ap.add_argument(
        "--trace",
        type=Path,
        default=ROOT / "reports" / "smoke.runs.jsonl",
        help="where the agent run's trace is written",
    )
    args = ap.parse_args()
    only = [c.strip() for c in args.only.split(",")] if args.only else list(CHECKS)

    import boto3
    from botocore.exceptions import BotoCoreError, ClientError

    session = boto3.Session(region_name=args.region)
    try:
        account = session.client("sts").get_caller_identity()["Account"]
    except (BotoCoreError, ClientError) as exc:
        print(f"cannot reach AWS: {exc}", file=sys.stderr)
        return 2

    stack = Stack(account=account, region=args.region, prefix=args.prefix)
    clients = Clients.from_session(session, invoke_timeout_s=INVOKE_TIMEOUT_S)
    run_id = f"smoke-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"
    started = datetime.now(UTC)

    print(f"regwatch smoke {run_id}: {args.prefix} in {args.region}")
    t0 = time.perf_counter()
    try:
        results = run(
            stack,
            clients,
            run_id=run_id,
            only=only,
            canary_timeout_s=args.canary_timeout,
            crawl_days=args.crawl_days,
            agent=AgentSmoke(
                cap_usd=args.agent_cap,
                model=args.agent_model,
                profile=args.profile,
                trace=args.trace,
                doc_id=args.agent_doc,
            ),
            on_result=lambda r: print(r.line(), flush=True),
        )
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    elapsed = time.perf_counter() - t0

    passed = sum(r.ok for r in results)
    print(f"{passed}/{len(results)} passed in {elapsed:.1f} s")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "run_id": run_id,
            "started_at": started.isoformat(),
            "git_sha": git_sha(),
            "region": args.region,
            "prefix": args.prefix,
            "elapsed_s": round(elapsed, 2),
            "passed": passed == len(results),
            "results": [
                {"name": r.name, "ok": r.ok, "latency_ms": round(r.latency_ms), "detail": r.detail}
                for r in results
            ],
        }
        args.json.write_text(json.dumps(report, indent=2) + "\n")

    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
