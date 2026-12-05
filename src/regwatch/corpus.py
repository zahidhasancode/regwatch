"""Searching and reading the crawled corpus.

Deliberately free of any MCP or agent dependency: the MCP server is a thin
wrapper over this, and the agent can call it directly. That keeps the retrieval
logic testable without a transport, and means a change of protocol does not
touch the part that decides what a search returns.

Retrieval is **BM25 over article-sized chunks**, with no embeddings yet. That is
a real baseline, not a placeholder: legal queries are full of exact terms —
CELEX numbers, "Annex XVII", "creosote" — and lexical matching is strong on
exactly those. Vectors come later as hybrid search, and the eval harness will
measure what they actually add rather than assuming it.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from functools import cached_property
from typing import Any

from .sources.base import RawStore
from .sources.extract import Chunk, chunk_document

_WORD = re.compile(r"[\w\-/]+", re.UNICODE)

# Stop words in the languages the corpus holds. Kept small on purpose: dropping
# too much hurts legal text, where "of" and "on" carry meaning in titles.
_STOP = {
    "the",
    "a",
    "an",
    "of",
    "and",
    "or",
    "to",
    "in",
    "for",
    "on",
    "by",
    "as",
    "is",
    "be",
    "this",
    "that",
    "with",
    "from",
    "it",
    "its",
    "el",
    "la",
    "los",
    "las",
    "de",
    "del",
    "y",
    "o",
    "en",
    "para",
    "por",
    "un",
    "una",
    "que",
    "se",
    "al",
    "lo",
}


def tokenise(text: str) -> list[str]:
    return [t for t in (m.group(0).lower() for m in _WORD.finditer(text)) if t not in _STOP]


@dataclass
class SearchHit:
    doc_id: str
    chunk_index: int
    heading: str
    text: str
    score: float
    title: str
    published: str
    source: str
    language: str

    def citation(self) -> str:
        """How this hit should be referred to in a brief."""
        return f"{self.doc_id}" + (f" {self.heading}" if self.heading else "")

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "citation": self.citation(),
            "heading": self.heading,
            "title": self.title,
            "published": self.published,
            "source": self.source,
            "language": self.language,
            "score": round(self.score, 4),
            "text": self.text,
        }


@dataclass
class _Indexed:
    chunk: Chunk
    tokens: list[str]
    counts: Counter
    meta: dict[str, Any]
    #: The chunk's own words, without the title. Within one document the title
    #: is on every chunk, so it cannot tell them apart; see `search`.
    body: Counter = field(default_factory=Counter)
    body_len: int = 0


@dataclass
class Corpus:
    """A searchable view over everything in the raw store.

    The index is built lazily and held in memory. At the scale this project
    runs — thousands of documents, not millions — that is the right trade:
    no extra service, no sync problem, and a rebuild is seconds.
    """

    store: RawStore
    source: str | None = None
    k1: float = 1.5
    b: float = 0.75
    max_chunk_chars: int = 6000
    _cache: dict[str, Any] = field(default_factory=dict, repr=False)

    # ----------------------------------------------------------------- index

    @cached_property
    def _documents(self) -> list[dict[str, Any]]:
        return list(self.store.iter_documents(self.source))

    @cached_property
    def _index(self) -> list[_Indexed]:
        indexed: list[_Indexed] = []
        for meta in self._documents:
            text, chunks = self._parsed(meta)
            if not text:
                continue
            for chunk in chunks:
                # The title is indexed with every chunk: a search for the subject
                # of a regulation should find its articles, not only its preamble.
                body = tokenise(chunk.text)
                tokens = tokenise(meta.get("title", "")) + body
                indexed.append(
                    _Indexed(
                        chunk=chunk,
                        tokens=tokens,
                        counts=Counter(tokens),
                        meta=meta,
                        body=Counter(body),
                        body_len=len(body),
                    )
                )
        return indexed

    def _parsed(self, meta: dict[str, Any]) -> tuple[str, list[Chunk]]:
        """Text and chunks for one stored version, parsed once. Chunking needs
        the stored markup, not only the text: BOE marks its own headings."""
        key = f"{meta['source']}/{meta['doc_id']}/{meta.get('sha256')}"
        if key in self._cache:
            return self._cache[key]
        content = self.store.get(meta["source"], meta["doc_id"], meta.get("sha256"))
        parsed: tuple[str, list[Chunk]] = ("", [])
        if content:
            parsed = chunk_document(content, doc_id=meta["doc_id"], max_chars=self.max_chunk_chars)
        self._cache[key] = parsed
        return parsed

    def _text_for(self, meta: dict[str, Any]) -> str:
        return self._parsed(meta)[0]

    @cached_property
    def _df(self) -> Counter:
        df: Counter = Counter()
        for item in self._index:
            df.update(set(item.tokens))
        return df

    @cached_property
    def _avg_len(self) -> float:
        if not self._index:
            return 0.0
        return sum(len(i.tokens) for i in self._index) / len(self._index)

    @cached_property
    def _avg_body_len(self) -> float:
        if not self._index:
            return 0.0
        return sum(i.body_len for i in self._index) / len(self._index)

    def refresh(self) -> None:
        """Drop the index. Call after a crawl adds documents."""
        for attr in ("_documents", "_index", "_df", "_avg_len", "_avg_body_len"):
            self.__dict__.pop(attr, None)
        self._cache.clear()

    # ---------------------------------------------------------------- search

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        since: date | str | None = None,
        until: date | str | None = None,
        language: str | None = None,
        doc_id: str | None = None,
    ) -> list[SearchHit]:
        """BM25 over chunks, with metadata filters applied before scoring.

        Across the corpus each chunk is scored with its document's title, so a
        search for a regulation's subject finds its articles. Within one
        document (`doc_id`) the title is on every chunk and tells them nothing
        apart: scored with it, the shortest chunks won — a repeal clause or the
        entry-into-force line ranked above the article that sets the
        obligation. So there, chunks are scored on their own words.
        """
        terms = tokenise(query)
        if not terms:
            return []

        n = len(self._index)
        if n == 0:
            return []

        since_s = since.isoformat() if isinstance(since, date) else since
        until_s = until.isoformat() if isinstance(until, date) else until

        hits: list[SearchHit] = []
        for item in self._index:
            meta = item.meta
            published = str(meta.get("published", ""))
            if since_s and published < since_s:
                continue
            if until_s and published > until_s:
                continue
            if language and meta.get("language") != language:
                continue
            if doc_id and meta.get("doc_id") != doc_id:
                continue

            if doc_id:
                score = self._bm25(terms, item.body, item.body_len, self._avg_body_len, n)
            else:
                score = self._bm25(terms, item.counts, len(item.tokens), self._avg_len, n)
            if score <= 0:
                continue

            hits.append(
                SearchHit(
                    doc_id=meta["doc_id"],
                    chunk_index=item.chunk.index,
                    heading=item.chunk.heading,
                    text=item.chunk.text,
                    score=score,
                    title=meta.get("title", ""),
                    published=published,
                    source=meta.get("source", ""),
                    language=meta.get("language", ""),
                )
            )

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:limit]

    def _bm25(self, terms: list[str], counts: Counter, length: int, avg: float, n: int) -> float:
        score = 0.0
        length = length or 1
        for term in terms:
            tf = counts.get(term, 0)
            if tf == 0:
                continue
            df = self._df.get(term, 0)
            idf = math.log(((n - df + 0.5) / (df + 0.5)) + 1.0)
            denom = tf + self.k1 * (1 - self.b + self.b * length / (avg or 1))
            score += idf * (tf * (self.k1 + 1)) / denom
        return score

    # ------------------------------------------------------------------ read

    def documents(
        self, *, since: date | str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        since_s = since.isoformat() if isinstance(since, date) else since
        out = []
        for meta in self._documents:
            if since_s and str(meta.get("published", "")) < since_s:
                continue
            out.append(
                {
                    k: meta.get(k)
                    for k in ("doc_id", "title", "published", "source", "language", "sha256")
                }
            )
            if len(out) >= limit:
                break
        return out

    def get(self, doc_id: str) -> dict[str, Any] | None:
        for meta in self._documents:
            if meta["doc_id"] == doc_id:
                text = self._text_for(meta)
                return {**meta, "text": text, "chars": len(text)}
        return None

    def articles(self, doc_id: str) -> list[dict[str, Any]]:
        """Every article in a document, as citable units."""
        meta = next((m for m in self._documents if m["doc_id"] == doc_id), None)
        if meta is None:
            return []
        _, chunks = self._parsed(meta)
        return [
            {
                "index": c.index,
                "heading": c.heading,
                "citation": f"{doc_id} {c.heading}".strip(),
                "chars": len(c.text),
                "text": c.text,
            }
            for c in chunks
        ]

    def article(self, doc_id: str, heading: str) -> dict[str, Any] | None:
        """One article by heading, e.g. "Article 5". Case-insensitive."""
        want = heading.strip().lower()
        for a in self.articles(doc_id):
            if a["heading"].lower() == want:
                return a
        return None

    def stats(self) -> dict[str, Any]:
        return {
            "documents": len(self._documents),
            "chunks": len(self._index),
            "vocabulary": len(self._df),
            "avg_chunk_tokens": round(self._avg_len, 1),
            "sources": sorted({m.get("source", "") for m in self._documents}),
            "languages": sorted({m.get("language", "") for m in self._documents}),
        }
