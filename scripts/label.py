#!/usr/bin/env python3
"""Label the documents a real run decided about, into the golden set.

    python scripts/label.py --run runs/decisions.jsonl --raw raw   # label a run, blind
    python scripts/label.py --run runs/decisions.jsonl --limit 20  # a sitting of 20
    python scripts/label.py --stats                                # progress, no labelling
    python scripts/label.py --from-store --raw raw                 # everything stored, newest first

The queue comes from a run's decisions file, because a golden set drawn from
whatever happens to be in the local store measures nothing: on 2026-12-05 that
store held 30 EUR-Lex documents, nearly all irrelevant to LexFlow, while the
real run decided about 487. See `run_queue` in regwatch/evals/labelling.py for
how the order is drawn (every document triage kept, mixed with an equal random
sample of those it dropped, then the rest of the dropped ones), and with which
seed.

**You are never shown what the agent decided.** Not its outcome, its triage
reason, its specialists' votes or its brief. Seeing it would anchor the label,
and a label anchored on the agent measures agreement with the agent.

The text shown is read from the raw store (`--raw` for a local copy, `--s3` for
the bucket), and its sha256 is checked against the version the agent read
before it is shown. No model is called.

For each document you answer:

    y  relevant to this company
    n  not relevant
    u  unsure: kept, but not scored, and offered again next time
    m  show more of the text
    s  skip for now
    q  save and quit

For a relevant document with two or more headings, you are then shown them
numbered and asked which passages a correct answer needs (`2,4-6`). They are
stored as `expected.relevant_citations`, which is what retrieval recall is
scored against: whether search finds those passages. Enter skips the question,
and the document then does not count towards search accuracy at all.

Saves after every decision, so stopping at any point loses nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from regwatch.evals.labelling import (  # noqa: E402
    DEFAULT_SEED,
    GoldenSet,
    Label,
    ProfileMismatch,
    article_choices,
    parse_picks,
    pending_documents,
    pending_in_order,
    read_decisions,
    run_queue,
    sha256_file,
)
from regwatch.profiles import company_view, load_profile  # noqa: E402
from regwatch.sources.base import RawStore  # noqa: E402
from regwatch.sources.extract import chunk_document, is_boe_xml, to_text  # noqa: E402

RULE = "─" * 78
PROFILE = "evals/profiles/lexflow-ai.json"
LANGUAGE = {"boe": "spa", "eur-lex": "eng"}
BOE_BODY = re.compile(rb"<texto[^>]*>.*</texto>", re.DOTALL)


def readable_text(content: bytes, text: str) -> str:
    """What the labeller reads. A BOE document's XML opens with a metadata
    block (department, dates, page numbers, PDF links) that the extracted text
    runs together into one line; the labeller is shown the body after it. The
    title is shown above it anyway. The agent's own view is not changed."""
    if is_boe_xml(content):
        body = BOE_BODY.search(content)
        if body:
            return to_text(body.group(0)) or text
    return text


def show_profile(data: dict) -> None:
    print(f"\n{RULE}\nProfile: {data['name']}  ({data['id']} v{data.get('version', '?')})")
    print("  Relevant when:")
    for line in data.get("relevant_when", []):
        print(f"    · {line}")
    print("  Not relevant when:")
    for line in data.get("not_relevant_when", []):
        print(f"    · {line}")
    print(RULE)


def show_document(item: dict, text: str, chunks, *, n: int, total: int, chars: int) -> None:
    print(f"\n{RULE}")
    print(
        f"[{n}/{total}]  {item['doc_id']}   {item.get('published', '?')}   {item.get('source', '')}"
    )
    print(f"\n  {item.get('title') or '(no title)'}\n")
    headings = [c.heading for c in chunks if c.heading and c.heading != "Preamble"]
    if headings:
        shown = ", ".join(headings[:8])
        more = f" (+{len(headings) - 8} more)" if len(headings) > 8 else ""
        print(f"  Articles: {shown}{more}")
    print(f"  {len(text):,} chars · {len(chunks)} chunks\n")
    body = " ".join(text.split())
    print("  " + body[:chars] + ("..." if len(body) > chars else ""))
    print(RULE)


def ask_articles(choices: list[str]) -> list[str]:
    """The headings the labeller picks out of `choices`; none on enter."""
    print("  Which passages does a correct answer need? Search accuracy is scored on these.")
    width = 39
    cells = [
        f"{i:>3}. {h if len(h) <= width - 7 else h[: width - 8] + '…'}"
        for i, h in enumerate(choices, start=1)
    ]
    for row in range(0, len(cells), 2):
        print("  " + "".join(cell.ljust(width) for cell in cells[row : row + 2]).rstrip())
    while True:
        answer = input(
            "  numbers, e.g. 2,4-6 (enter: skip, and this document won't count "
            "towards search accuracy): "
        ).strip()
        try:
            return [choices[i - 1] for i in parse_picks(answer, len(choices))]
        except ValueError as exc:
            print(f"  {exc}. Try again, or press enter to skip.")


def open_store(args):
    if args.s3:
        from regwatch.sources.s3store import S3RawStore

        return S3RawStore(bucket=args.s3)
    return RawStore(args.raw)


def resolve_sha256(store, item: dict) -> tuple[str | None, str]:
    """The sha256 of the version the agent read, and how it is known.

    New decision records carry it. Older ones do not, and then it is only
    certain when the store holds a single version of the document: with two,
    the agent may have read either, and a label must not guess which.
    """
    if item.get("sha256"):
        return item["sha256"], "decision record"
    versions = store.versions(item["source"], item["doc_id"])
    if len(versions) == 1:
        return versions[0], "only stored version"
    return None, f"{len(versions)} stored versions"


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", default="runs/decisions.jsonl", help="a run's decisions file")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="seed for the queue order")
    ap.add_argument("--raw", default="raw", help="local raw store holding the run's documents")
    ap.add_argument("--s3", default=None, help="read documents from this bucket instead")
    ap.add_argument(
        "--from-store",
        action="store_true",
        help="label everything in the store, newest first, instead of a run (not blind)",
    )
    ap.add_argument("--golden", default="evals/golden/relevance.json")
    ap.add_argument("--profile", default=PROFILE)
    ap.add_argument("--limit", type=int, default=0, help="stop after this many (0 = no limit)")
    ap.add_argument("--chars", type=int, default=900, help="characters of text to show")
    ap.add_argument("--by", default=None, help="who is labelling (defaults to $USER)")
    ap.add_argument("--stats", action="store_true", help="show progress and exit")
    args = ap.parse_args()

    profile_data = load_profile(Path(args.profile))
    profile_id = profile_data["id"]
    profile_version = profile_data.get("version")
    try:
        golden = GoldenSet.load(args.golden, profile_id=profile_id)
    except ProfileMismatch as exc:
        raise SystemExit(str(exc)) from None
    store = open_store(args)

    queue_meta: dict = {}
    if args.from_store:
        candidates = [
            {
                "doc_id": m["doc_id"],
                "title": m.get("title", ""),
                "published": m.get("published", ""),
                "source": m.get("source", "eur-lex"),
                "sha256": m.get("sha256"),
            }
            for m in store.iter_documents()
        ]
        queue = pending_documents(candidates, golden)
    else:
        run_path = Path(args.run)
        if not run_path.exists():
            raise SystemExit(
                f"No decisions file at {run_path}. Pass --run with a real run's "
                "runs/decisions.jsonl. (--from-store labels the raw store instead, but "
                "a store that is not what the agent ran over measures nothing.)"
            )
        decisions = read_decisions(run_path)
        run_versions = {
            d.get("profile_version") for d in decisions if d.get("company") == profile_id
        }
        if run_versions and run_versions != {profile_version}:
            raise SystemExit(
                f"The run used {profile_id} version(s) {sorted(map(str, run_versions))}; "
                f"{args.profile} is version {profile_version}. Labels must be made against "
                "the profile the agent was given."
            )
        try:
            full = run_queue(decisions, profile_id=profile_id, seed=args.seed)
        except ValueError as exc:
            raise SystemExit(f"{exc} ({run_path}). Is --profile the one the run used?") from None
        queue_meta = {
            "run": run_path.name,
            "run_sha256": sha256_file(run_path),
            "seed": args.seed,
            "size": len(full),
        }
        queue = pending_in_order(full, golden)

    if args.stats:
        c = golden.counts()
        print(f"\nGolden set: {args.golden}")
        placeholders = sum(1 for t in golden.tasks if "placeholder" in t.get("tags", []))
        print(f"  profile      {golden.profile_id} v{profile_version}")
        print(
            f"  labelled     {c['total']}  (relevant {c['relevant']}, "
            f"not relevant {c['not_relevant']}, unsure {c['unsure']})"
        )
        if placeholders:
            print(f"  placeholders {placeholders} of those, not real labels")
        if queue_meta:
            print(f"  run          {args.run}  ({queue_meta['size']} documents, seed {args.seed})")
        print(f"  pending      {len(queue)}")
        if c["unsure"]:
            print(f"  unsure ids   {', '.join(golden.unsure_ids()[:10])}")
        print()
        return 0

    if args.limit:
        queue = queue[: args.limit]
    if not queue:
        print("Nothing pending.")
        return 0

    labeller = args.by or os.environ.get("USER", "unknown")
    show_profile(profile_data)
    if queue_meta:
        print(
            f"\nFrom {args.run}: {queue_meta['size']} documents, in a seeded random order "
            f"(seed {args.seed}).\nThe agent's decision on each is hidden. Judge each one "
            "against the profile above."
        )
    print(f"\n{len(queue)} documents to label as '{labeller}'.")
    print("Answer y / n / u (unsure) / m (more text) / s (skip) / q (quit).\n")

    added = replaced = skipped = 0

    for i, item in enumerate(queue, start=1):
        sha256, basis = resolve_sha256(store, item)
        if sha256 is None:
            print(
                f"  ! {item['doc_id']}: cannot tell which version the agent read ({basis}); skipped"
            )
            skipped += 1
            continue
        content = store.get(item["source"], item["doc_id"], sha256)
        if content is None:
            print(f"  ! no stored content for {item['doc_id']} at {sha256[:12]}; skipped")
            skipped += 1
            continue
        if hashlib.sha256(content).hexdigest() != sha256:
            print(f"  ! {item['doc_id']}: stored bytes do not match {sha256[:12]}; skipped")
            skipped += 1
            continue
        text, chunks = chunk_document(content, doc_id=item["doc_id"])
        text = readable_text(content, text)

        chars = args.chars
        started = time.monotonic()

        while True:
            show_document(item, text, chunks, n=i, total=len(queue), chars=chars)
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
        relevant_citations: list[str] = []
        if relevant:
            cite = input(f"  must cite [{item['doc_id']}] (enter to accept): ").strip()
            must_cite = cite or item["doc_id"]
            choices = article_choices(chunks)
            if len(choices) >= 2:
                relevant_citations = [f"{item['doc_id']} {h}" for h in ask_articles(choices)]

        extra = {"sha256_basis": basis}
        if queue_meta:
            extra["queue"] = {
                "run": queue_meta["run"],
                "run_sha256": queue_meta["run_sha256"],
                "seed": queue_meta["seed"],
                "position": item.get("position"),
            }

        action = golden.record(
            doc_id=item["doc_id"],
            title=item.get("title") or "",
            published=item.get("published") or "",
            source=item["source"],
            language=LANGUAGE.get(item["source"], "und"),
            # The same view the agent is given, criteria included, so a
            # label and a prediction are judged against the same text.
            profile=company_view(profile_data),
            label=Label(
                doc_id=item["doc_id"],
                relevant=relevant,
                reason=reason,
                must_cite=must_cite,
                relevant_citations=relevant_citations,
                labelled_by=labeller,
                sha256=sha256,
                seconds_spent=round(time.monotonic() - started, 1),
                profile_version=profile_version,
                origin="label.py",
                extra=extra,
            ),
            sha256=sha256,
        )  # saved under a lock after every decision: an hour of judgement must survive a crash

        if action == "added":
            added += 1
        else:
            replaced += 1

        c = golden.counts()
        print(
            f"  {action}. total {c['total']} "
            f"(relevant {c['relevant']}, not {c['not_relevant']}, unsure {c['unsure']})"
        )

    c = golden.counts()
    print(f"\n{RULE}")
    print(f"Added {added}, replaced {replaced}, skipped {skipped}.")
    print(
        f"Golden set now {c['total']} tasks: {c['relevant']} relevant, "
        f"{c['not_relevant']} not relevant, {c['unsure']} unsure."
    )
    print(f"Saved to {args.golden}")
    scored = (
        c["total"]
        - c["unsure"]
        - sum(1 for t in golden.tasks if "placeholder" in t.get("tags", []))
    )
    if scored < 20:
        print(f"\n  {20 - scored} more scored labels to reach a set worth quoting a number from.")
    print(RULE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
