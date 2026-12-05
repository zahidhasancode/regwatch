#!/usr/bin/env python3
"""Label crawled documents into the golden set.

    python scripts/label.py                       # label everything unlabelled
    python scripts/label.py --limit 20            # a sitting of 20
    python scripts/label.py --relabel             # revisit decided ones too
    python scripts/label.py --stats               # progress, no labelling

Works entirely offline against documents already crawled. Saves after every
decision, so stopping at any point loses nothing.

For each document you answer:

    y  relevant to this company
    n  not relevant
    u  unsure — kept, but not scored, and offered again next time
    m  show more of the text
    s  skip for now
    q  save and quit
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from regwatch.evals.labelling import GoldenSet, Label, pending_documents  # noqa: E402
from regwatch.profiles import company_view, load_profile  # noqa: E402
from regwatch.sources.base import RawStore  # noqa: E402
from regwatch.sources.extract import chunk_document  # noqa: E402

RULE = "─" * 78


def show_profile(data: dict) -> None:
    print(f"\n{RULE}\nProfile: {data['name']}  ({data['id']})")
    print("  Relevant when:")
    for line in data.get("relevant_when", []):
        print(f"    · {line}")
    print("  Not relevant when:")
    for line in data.get("not_relevant_when", []):
        print(f"    · {line}")
    print(RULE)


def show_document(meta: dict, text: str, chunks, *, n: int, total: int, chars: int) -> None:
    print(f"\n{RULE}")
    print(
        f"[{n}/{total}]  {meta['doc_id']}   {meta.get('published', '?')}   {meta.get('source', '')}"
    )
    print(f"\n  {meta.get('title', '(no title)')}\n")
    headings = [c.heading for c in chunks if c.heading and c.heading != "Preamble"]
    if headings:
        shown = ", ".join(headings[:8])
        more = f" (+{len(headings) - 8} more)" if len(headings) > 8 else ""
        print(f"  Articles: {shown}{more}")
    print(f"  {len(text):,} chars · {len(chunks)} chunks\n")
    body = " ".join(text.split())
    print("  " + body[:chars] + ("..." if len(body) > chars else ""))
    print(RULE)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--raw", default="raw")
    ap.add_argument("--golden", default="evals/golden/relevance.json")
    ap.add_argument("--profile", default="evals/profiles/spanish-software-sme.json")
    ap.add_argument("--source", default=None, help="limit to one source, e.g. eur-lex")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many (0 = no limit)")
    ap.add_argument("--chars", type=int, default=900, help="characters of text to show")
    ap.add_argument("--relabel", action="store_true", help="include already-decided documents")
    ap.add_argument("--by", default=None, help="who is labelling (defaults to $USER)")
    ap.add_argument("--stats", action="store_true", help="show progress and exit")
    args = ap.parse_args()

    profile_data = load_profile(Path(args.profile))
    golden = GoldenSet.load(args.golden, profile_id=profile_data["id"])
    store = RawStore(args.raw)

    candidates = [
        {
            "doc_id": m["doc_id"],
            "title": m.get("title", ""),
            "published": m.get("published", ""),
            "source": m.get("source", "eur-lex"),
            "language": m.get("language", "eng"),
            "sha256": m.get("sha256"),
            "_meta": m,
        }
        for m in store.iter_documents(args.source)
    ]

    if args.stats:
        c = golden.counts()
        print(f"\nGolden set: {args.golden}")
        print(f"  profile      {golden.profile_id}")
        print(
            f"  labelled     {c['total']}  (relevant {c['relevant']}, "
            f"not relevant {c['not_relevant']}, unsure {c['unsure']})"
        )
        print(f"  in raw store {len(candidates)}")
        print(f"  pending      {len(pending_documents(candidates, golden))}")
        if c["unsure"]:
            print(f"  unsure ids   {', '.join(golden.unsure_ids()[:10])}")
        print()
        return 0

    if not candidates:
        print(f"No documents in {args.raw}. Run `make crawl` first.")
        return 1

    pending = pending_documents(candidates, golden, relabel=args.relabel)
    if args.limit:
        pending = pending[: args.limit]

    if not pending:
        print("Nothing pending. Everything in the raw store is labelled.")
        return 0

    labeller = args.by or __import__("os").environ.get("USER", "unknown")
    show_profile(profile_data)
    print(f"\n{len(pending)} documents to label as '{labeller}'.")
    print("Answer y / n / u (unsure) / m (more text) / s (skip) / q (quit).\n")

    added = replaced = skipped = 0

    for i, cand in enumerate(pending, start=1):
        content = store.get(cand["source"], cand["doc_id"], cand["sha256"])
        if content is None:
            print(f"  ! no stored content for {cand['doc_id']}, skipping")
            continue
        text, chunks = chunk_document(content, doc_id=cand["doc_id"])

        chars = args.chars
        started = time.monotonic()

        while True:
            show_document(cand["_meta"], text, chunks, n=i, total=len(pending), chars=chars)
            answer = input("  relevant? [y/n/u/m/s/q] ").strip().lower()

            if answer == "m":
                chars = min(chars * 3, len(text))
                continue
            if answer in {"y", "n", "u", "s", "q"}:
                break
            print("  Please answer y, n, u, m, s or q.")

        if answer == "q":
            break
        if answer == "s":
            skipped += 1
            continue

        relevant = {"y": True, "n": False, "u": None}[answer]
        reason = input("  one-line reason (optional): ").strip()

        must_cite = None
        if relevant:
            cite = input(f"  must cite [{cand['doc_id']}] (enter to accept): ").strip()
            must_cite = cite or cand["doc_id"]

        action = golden.upsert(
            doc_id=cand["doc_id"],
            title=cand["title"],
            published=cand["published"],
            source=cand["source"],
            language=cand["language"],
            # The same view the agent is given, criteria included, so a
            # label and a prediction are judged against the same text.
            profile=company_view(profile_data),
            label=Label(
                doc_id=cand["doc_id"],
                relevant=relevant,
                reason=reason,
                must_cite=must_cite,
                labelled_by=labeller,
                sha256=cand["sha256"],
                seconds_spent=round(time.monotonic() - started, 1),
            ),
            sha256=cand["sha256"],
        )
        golden.save()  # after every decision: an hour of judgement must survive a crash

        if action == "added":
            added += 1
        else:
            replaced += 1

        c = golden.counts()
        print(
            f"  {action}. total {c['total']} "
            f"(relevant {c['relevant']}, not {c['not_relevant']}, unsure {c['unsure']})"
        )

    golden.save()
    c = golden.counts()
    print(f"\n{RULE}")
    print(f"Added {added}, replaced {replaced}, skipped {skipped}.")
    print(
        f"Golden set now {c['total']} tasks: {c['relevant']} relevant, "
        f"{c['not_relevant']} not relevant, {c['unsure']} unsure."
    )
    print(f"Saved to {args.golden}")
    if c["total"] < 20:
        print(f"\n  {20 - c['total']} more to reach a set worth quoting a number from.")
    print(RULE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
