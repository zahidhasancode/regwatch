#!/usr/bin/env python3
"""Crawl a source into the raw store.

    python scripts/crawl.py --days 3 --limit 5            # discover and fetch
    python scripts/crawl.py --days 7 --discover-only      # no fetching, just list
    python scripts/crawl.py --days 1 --limit 3 --show     # print extracted chunks

Fetch once, keep forever: bytes are stored content-addressed, so re-running a
crawl over a window already fetched costs one SPARQL query and no downloads.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from regwatch.sources.base import RawStore  # noqa: E402
from regwatch.sources.boe import BoeSource  # noqa: E402
from regwatch.sources.eurlex import EurLexSource  # noqa: E402
from regwatch.sources.extract import chunk_document  # noqa: E402
from regwatch.sources.s3store import S3RawStore  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--days", type=int, default=3, help="how far back to look")
    ap.add_argument("--limit", type=int, default=10, help="max documents to fetch")
    ap.add_argument(
        "--source",
        default="eur-lex",
        choices=["eur-lex", "boe"],
        help="which source to crawl",
    )
    ap.add_argument("--language", default=None, help="ISO 639-3 code; defaults per source")
    ap.add_argument("--raw", default="raw", help="raw store directory")
    ap.add_argument(
        "--s3",
        metavar="BUCKET",
        default=os.environ.get("REGWATCH_BUCKET"),
        help="store in this S3 bucket instead of on disk (default: $REGWATCH_BUCKET)",
    )
    ap.add_argument(
        "--local",
        action="store_true",
        help="force the local store even when $REGWATCH_BUCKET is set",
    )
    ap.add_argument(
        "--require-s3",
        action="store_true",
        help="fail if no bucket is configured, instead of falling back to disk",
    )
    ap.add_argument(
        "--no-conditional",
        action="store_true",
        help="skip If-None-Match and download everything (for measuring the saving)",
    )
    ap.add_argument("--discover-only", action="store_true")
    ap.add_argument("--show", action="store_true", help="print the first chunks of each document")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    until = date.today()
    since = until - timedelta(days=args.days)

    if args.require_s3 and (args.local or not args.s3):
        raise SystemExit(
            "--require-s3 was given but no bucket is configured. Set REGWATCH_BUCKET "
            "in .env (terraform -chdir=infra output -raw env_file) or pass --s3 BUCKET.\n"
            "Falling back to local storage silently would make this look like it worked."
        )

    if args.s3 and not args.local:
        store = S3RawStore(bucket=args.s3)
        where = f"s3://{args.s3}/raw"
    else:
        store = RawStore(args.raw)
        where = str(Path(args.raw).resolve())
    print(f"Storing in: {where}")

    if args.source == "boe":
        language = args.language or "spa"
        source = BoeSource(language=language)
    else:
        language = args.language or "eng"
        source = EurLexSource(language=language, limit=max(args.limit, 50))

    print(f"Discovering {args.source} documents, {since} to {until} ({language})...")
    with source as src:
        refs = list(src.discover(since, until))
        print(f"  {len(refs)} documents in window\n")

        if args.discover_only:
            for r in refs[: args.limit]:
                print(f"  {r.doc_id:<14} {r.published}  {r.title[:70]}")
            return 0

        fetched = changed_n = skipped = unmodified = failed = 0
        total_bytes = 0

        for ref in refs[: args.limit]:
            held = store.metadata(ref.source, ref.doc_id) or {}
            known_etag = None if args.no_conditional else held.get("etag")
            options = {}
            if args.source == "eur-lex":
                # As in the Lambda: never let a PDF replace text already held.
                options["or_pdf"] = not held or "pdf" in held.get("content_type", "")
            try:
                doc = src.fetch(ref, etag=known_etag, **options)
            except Exception as exc:  # noqa: BLE001 — one bad document must not stop the crawl
                failed += 1
                print(f"  FAIL {ref.doc_id}: {exc}")
                continue

            if doc is None:
                # 304: the server says it has not changed, so nothing was
                # downloaded and nothing downstream needs to run.
                unmodified += 1
                print(f"  304  {ref.doc_id:<14} {'—':>9}   {ref.title[:52]}")
                continue

            path, changed = store.put(doc)
            fetched += 1
            total_bytes += len(doc.content)
            if changed:
                changed_n += 1
            else:
                skipped += 1

            flag = "NEW " if changed else "same"
            print(f"  {flag} {ref.doc_id:<14} {len(doc.content):>9,}B  {ref.title[:52]}")

            if args.show:
                text, chunks = chunk_document(doc.content, doc_id=ref.doc_id)
                print(f"       {len(text):,} chars -> {len(chunks)} chunks")
                for c in chunks[:3]:
                    preview = " ".join(c.text.split())[:100]
                    print(f"         [{c.index}] {c.heading or '(no heading)'}: {preview}...")

        print(
            f"\ndownloaded {fetched}  changed {changed_n}  same-bytes {skipped}  "
            f"not-modified(304) {unmodified}  failed {failed}  {total_bytes:,} bytes"
        )
        print(f"raw store: {where}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
