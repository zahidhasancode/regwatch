"""From the raw store to LangChain `Document`s, split at article boundaries.

Needs the `retrieval` extra. Two LangChain pieces, each used for the job its
interface exists for:

* `RawStoreLoader` is a `BaseLoader`. It turns the content-addressed raw store,
  local or S3, into `Document`s carrying the metadata the system relies on:
  source, language, published date, BOE section, title and sha256.
* `ArticleTextSplitter` is a `TextSplitter`, so it composes with any LangChain
  pipeline (`split_documents`, `transform_documents`). The splitting itself is
  `chunk_by_article`, the existing article-aware chunker, unchanged, given the
  same inputs `Corpus` gives it through `chunk_document`: for BOE XML, the
  heading positions the publisher marked, which only the raw XML carries. The
  loader reads them and passes them to the splitter in the metadata, so the
  vector index and BM25 cut every document into the same chunks.

**Why not a stock LangChain splitter.** `RecursiveCharacterTextSplitter` with
the article-heading regex as its first separator was tried, and it cannot keep
citations at article level, for two structural reasons (both pinned in
tests/test_retrieval_ingest.py):

1. It *merges* neighbouring splits up to `chunk_size`, so a preamble and two
   short articles become one chunk, which can only be cited as one of them.
2. It has no notion of a heading. A long article split in two leaves the second
   half with no "Article 3" anywhere in it, and the heading itself can end up
   as a chunk of its own.

The heading regex is not a plain separator either: it encodes the BOE em-space
rule that found zero BOE articles when it was got wrong, and its capture group
breaks LangChain's regex splitting outright. So the chunker stays ours, behind
LangChain's interface, and produces exactly the chunk ids BM25 indexes. That
identity is what lets hybrid retrieval fuse the two rankings by id.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import TextSplitter

from ..sources.extract import boe_text, chunk_by_article, is_boe_xml, to_text

# The corpus's defaults, so the vector index and BM25 see the same chunks.
MAX_CHUNK_CHARS = 6000
OVERLAP_CHARS = 200
#: Metadata key carrying a BOE document's marked heading positions from the
#: loader to the splitter. Removed there: chunks do not carry it.
HEADING_SPANS = "heading_spans"


def document_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    """The stored document's metadata, flattened to what an index can filter on.

    `section` is the BOE section code (I, III, ...); EUR-Lex has none.
    """
    extra = meta.get("meta") or {}
    return {
        "doc_id": meta["doc_id"],
        "title": meta.get("title", ""),
        "source": meta.get("source", ""),
        "language": meta.get("language", ""),
        "published": str(meta.get("published", "")),
        "sha256": meta.get("sha256", ""),
        "url": meta.get("url", ""),
        "section": str(extra.get("section") or ""),
        "section_name": str(extra.get("section_name") or ""),
    }


class RawStoreLoader(BaseLoader):
    """Every current document in a raw store, as plain text with its metadata.

    Reads exactly what `Corpus` reads: the `latest` version of each document,
    extracted as `chunk_document` extracts it, skipping documents with no text.
    A BOE XML document also carries its marked heading positions (an empty
    list when it marks none, which means one chunk, not a regex guess).
    """

    def __init__(self, store: Any, *, source: str | None = None):
        self.store = store
        self.source = source

    def lazy_load(self) -> Iterator[Document]:
        for meta in self.store.iter_documents(self.source):
            content = self.store.get(meta["source"], meta["doc_id"], meta.get("sha256"))
            if not content:
                continue
            metadata = document_metadata(meta)
            if is_boe_xml(content):
                text, spans = boe_text(content)
                metadata[HEADING_SPANS] = spans
            else:
                text = to_text(content)
            if text:
                yield Document(page_content=text, metadata=metadata)


class ArticleTextSplitter(TextSplitter):
    """`chunk_by_article` behind LangChain's splitter interface.

    Each output `Document` keeps its source metadata and adds the article
    `heading`, the `chunk_index` and the `chunk_id` (`<doc_id>#<index>`) that
    BM25 uses for the same text.
    """

    def __init__(self, *, max_chars: int = MAX_CHUNK_CHARS, overlap_chars: int = OVERLAP_CHARS):
        super().__init__(chunk_size=max_chars, chunk_overlap=overlap_chars)
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars

    def split_text(self, text: str) -> list[str]:
        return [c.text for c in self._chunks(text, doc_id="")]

    def create_documents(
        self, texts: list[str], metadatas: list[dict[Any, Any]] | None = None
    ) -> list[Document]:
        metadatas = metadatas or [{} for _ in texts]
        out: list[Document] = []
        for text, meta in zip(texts, metadatas, strict=True):
            meta = dict(meta)
            spans = meta.pop(HEADING_SPANS, None)
            doc_id = str(meta.get("doc_id", ""))
            for chunk in self._chunks(text, doc_id=doc_id, spans=spans):
                out.append(
                    Document(
                        page_content=chunk.text,
                        metadata={
                            **meta,
                            "heading": chunk.heading,
                            "chunk_index": chunk.index,
                            "chunk_id": f"{doc_id}#{chunk.index}",
                        },
                    )
                )
        return out

    def _chunks(self, text: str, *, doc_id: str, spans: Any = None):
        return chunk_by_article(
            text,
            doc_id=doc_id,
            max_chars=self.max_chars,
            overlap_chars=self.overlap_chars,
            spans=spans,
        )


def load_chunks(store: Any, *, source: str | None = None) -> list[Document]:
    """Raw store to article chunks: the whole LangChain half of ingestion."""
    return ArticleTextSplitter().split_documents(RawStoreLoader(store, source=source).lazy_load())
