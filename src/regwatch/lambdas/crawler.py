"""Lambda handler for the scheduled crawl.

Triggered by an SQS message that EventBridge puts on the queue:

    {"task": "crawl", "days": 10, "language": "eng", "limit": 200}

Deliberately needs no model and no API key: this stage only fetches documents
into S3, so it can run daily from the first deploy at effectively zero cost.
The agent runs separately, over what this leaves behind.

Three things this handler does that a naive one would not:

* **Partial batch failures are reported.** With `ReportBatchItemFailures` on the
  event source mapping, returning the ids of the messages that failed means
  only those are retried. Without it, one bad message sends the whole batch
  round again and the good ones are reprocessed.
* **A failed document does not fail the crawl.** One regulator returning a 500
  should not discard the other forty-nine documents, so per-document errors are
  counted and logged and the run continues.
* **A batch in which nothing succeeded is raised as an error.** Returning
  `batchItemFailures` is a successful invocation as far as Lambda is concerned,
  so the `Errors` metric stays at 0 and an alarm on it never fires. That hid a
  crawl that failed three times on 2026-12-06 (docs/INCIDENTS.md).

It also acknowledges smoke-test canaries, `{"task": "smoke", "id": "..."}`, by
logging their id and doing nothing else. `scripts/smoke.py` sends one through
the real path (queue, event source mapping, this function) and waits for that
log line, which proves the path without the test ever receiving from a queue
this function consumes.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import date, timedelta
from typing import Any

from ..sources.eurlex import EurLexSource
from ..sources.s3store import S3RawStore

logger = logging.getLogger()
logger.setLevel(os.environ.get("LOG_LEVEL", "INFO"))


SMOKE_TASK = "smoke"


class ConfigError(RuntimeError):
    pass


class BatchFailed(RuntimeError):
    """Every message in the batch failed, so the invocation itself has failed."""


def _bucket() -> str:
    bucket = os.environ.get("REGWATCH_BUCKET")
    if not bucket:
        raise ConfigError(
            "REGWATCH_BUCKET is not set. Refusing to run: a crawl that silently "
            "stores nowhere looks like a success and is not."
        )
    return bucket


def crawl(
    *,
    days: int = 10,
    language: str = "eng",
    limit: int = 200,
    bucket: str | None = None,
) -> dict[str, Any]:
    """Discover and fetch a window of documents. Returns a summary."""
    store = S3RawStore(bucket=bucket or _bucket())
    until = date.today()
    since = until - timedelta(days=days)

    summary = {
        "since": since.isoformat(),
        "until": until.isoformat(),
        "language": language,
        "discovered": 0,
        "downloaded": 0,
        "changed": 0,
        "not_modified": 0,
        "failed": 0,
        "bytes": 0,
        # Which documents this run fetched or confirmed unchanged, so a caller
        # can check them in the bucket rather than trust the counts.
        "doc_ids": [],
    }

    with EurLexSource(language=language, limit=limit) as src:
        refs = list(src.discover(since, until))
        summary["discovered"] = len(refs)

        for ref in refs:
            try:
                etag = store.current_etag(ref.source, ref.doc_id)
                doc = src.fetch(ref, etag=etag)
            except Exception as exc:  # noqa: BLE001 — one document must not stop the crawl
                summary["failed"] += 1
                logger.warning(
                    json.dumps(
                        {"event": "fetch_failed", "doc_id": ref.doc_id, "error": str(exc)[:300]}
                    )
                )
                continue

            if doc is None:
                summary["not_modified"] += 1
                summary["doc_ids"].append(ref.doc_id)
                continue

            _, changed = store.put(doc)
            summary["downloaded"] += 1
            summary["doc_ids"].append(ref.doc_id)
            summary["bytes"] += len(doc.content)
            if changed:
                summary["changed"] += 1
                logger.info(
                    json.dumps(
                        {
                            "event": "document_changed",
                            "doc_id": ref.doc_id,
                            "published": ref.published.isoformat(),
                            "bytes": len(doc.content),
                        }
                    )
                )

    logger.info(json.dumps({"event": "crawl_complete", **summary}))
    return summary


def handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """SQS entry point.

    Returns `batchItemFailures` so only the messages that actually failed are
    retried, rather than the whole batch. If every message failed there is no
    good one to protect, so it raises instead: SQS retries the same messages
    either way, and Lambda counts an error that the alarm can see.
    """
    records = event.get("Records") or []
    if not records:
        # Direct invocation, e.g. a manual test from the console.
        return crawl(**_params(event))

    failures: list[dict[str, str]] = []
    results: list[dict[str, Any]] = []

    for record in records:
        message_id = record.get("messageId", "?")
        try:
            body = json.loads(record.get("body") or "{}")
        except json.JSONDecodeError as exc:
            # Malformed messages will never parse, however often they are
            # retried, so let them go to the DLQ rather than loop.
            logger.error(
                json.dumps({"event": "bad_message", "messageId": message_id, "error": str(exc)})
            )
            failures.append({"itemIdentifier": message_id})
            continue

        if isinstance(body, dict) and body.get("task") == SMOKE_TASK:
            # Acknowledge and stop: a smoke test proves the delivery path, and
            # must not start a crawl every time someone pushes to main.
            canary = str(body.get("id", ""))[:80]
            logger.info(
                json.dumps({"event": "smoke_canary", "id": canary, "messageId": message_id})
            )
            results.append({"task": SMOKE_TASK, "id": canary})
            continue

        try:
            results.append(crawl(**_params(body)))
        except Exception as exc:  # noqa: BLE001 — report it, let SQS retry this one
            logger.exception(json.dumps({"event": "crawl_failed", "messageId": message_id}))
            failures.append({"itemIdentifier": message_id})
            _ = exc

    if len(failures) == len(records):
        ids = ", ".join(f["itemIdentifier"] for f in failures)
        raise BatchFailed(f"all {len(failures)} message(s) in the batch failed: {ids}")

    return {"batchItemFailures": failures, "results": results}


def _params(body: dict[str, Any]) -> dict[str, Any]:
    """Pull crawl parameters out of a message, with safe bounds.

    Clamped because the message comes from a schedule that someone may edit:
    a typo asking for 10,000 days should not produce a very expensive crawl.
    """
    return {
        "days": max(1, min(int(body.get("days", 10)), 90)),
        "language": str(body.get("language", "eng")),
        "limit": max(1, min(int(body.get("limit", 200)), 500)),
    }
