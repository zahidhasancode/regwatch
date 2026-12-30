"""The LlamaIndex vector index: built from the LangChain chunks, kept as files.

Needs the `retrieval` extra.

**Storage.** LlamaIndex's `SimpleVectorStore`, persisted as JSON next to its
docstore. Nothing is hosted: no pgvector server (about €12–15 a month, more than
the project's whole AWS budget) and no vector database service. At a few
hundred chunks a brute-force scan is a few milliseconds, and the files sit in
`index/`.

**Nodes.** One `TextNode` per article chunk, with the chunk id BM25 uses
(`<doc_id>#<index>`) and the metadata the rest of the system relies on: source,
language, published date, BOE section, title, heading and sha256. Each node's
source document is its regulation. That is not decoration: when a node is
stored, LlamaIndex overwrites a `doc_id` metadata key with the node's source
document id (`node_to_metadata_dict`), so without it a `doc_id` filter would
match nothing. It also makes `delete_ref_doc(doc_id)` drop one regulation's
chunks.

Only the title is embedded alongside the text, mirroring BM25, which indexes
the title with every chunk; the heading is already the chunk's first line.

**Staleness.** The manifest records which document versions were embedded.
Every search filters to the versions the raw store holds now, so a document
that changed since the build drops out of vector results instead of returning
text the corpus no longer has. Hybrid still finds it through BM25.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.schema import MetadataMode, NodeRelationship, RelatedNodeInfo, TextNode
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters

from ..corpus import Corpus, SearchHit
from ..telemetry.pricing import price_for
from .ingest import MAX_CHUNK_CHARS, load_chunks
from .settings import BedrockSettings

MANIFEST = "manifest.json"
FORMAT = 1
# Embedded alongside the chunk text; everything else is metadata only.
EMBEDDED_METADATA = ("title",)
# Characters per token for the cost estimate. Deliberately low, so the
# estimate errs high; Titan reports the true count on every call.
CHARS_PER_TOKEN = 4.0


def corpus_fingerprint(documents: list[dict[str, Any]]) -> str:
    """One hash for the exact set of document versions."""
    keys = sorted(f"{d.get('source')}/{d.get('doc_id')}:{d.get('sha256')}" for d in documents)
    return hashlib.sha256("\n".join(keys).encode()).hexdigest()


def to_nodes(chunks: list[Document]) -> list[TextNode]:
    nodes = []
    for chunk in chunks:
        meta = dict(chunk.metadata)
        node = TextNode(
            id_=meta["chunk_id"],
            text=chunk.page_content,
            metadata=meta,
            excluded_embed_metadata_keys=[k for k in meta if k not in EMBEDDED_METADATA],
            excluded_llm_metadata_keys=[k for k in meta if k not in EMBEDDED_METADATA],
        )
        node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(node_id=meta["doc_id"])
        nodes.append(node)
    return nodes


def nodes_from_store(store: Any, *, source: str | None = None) -> list[TextNode]:
    """Raw store -> LangChain loader and splitter -> LlamaIndex nodes."""
    return to_nodes(load_chunks(store, source=source))


def estimate(nodes: list[TextNode], *, model: str) -> dict[str, Any]:
    """What embedding these nodes will cost, before any call is made."""
    chars = sum(len(n.get_content(metadata_mode=MetadataMode.EMBED)) for n in nodes)
    tokens = int(chars / CHARS_PER_TOKEN)
    price = price_for(model)
    return {
        "model": model,
        "chunks": len(nodes),
        "chars": chars,
        "tokens_estimate": tokens,
        "usd_per_million_tokens": price.input,
        "cost_estimate_usd": round(price.cost(tokens_in=tokens), 6),
    }


def build_index(
    nodes: list[TextNode],
    *,
    embed_model: Any,
    meter: Any,
    persist_dir: str | Path,
    settings: BedrockSettings,
    documents: list[dict[str, Any]],
) -> dict[str, Any]:
    """Embed every node and persist the index. Returns the manifest.

    Written to a sibling directory and moved into place only when complete, so
    an interrupted build never leaves a half index that a later load would use.
    """
    target = Path(persist_dir)
    staging = target.with_name(target.name + ".building")
    if staging.exists():
        shutil.rmtree(staging)

    index = VectorStoreIndex(nodes=nodes, embed_model=embed_model, show_progress=False)
    index.storage_context.persist(persist_dir=str(staging))

    manifest = {
        "format": FORMAT,
        "built_at": datetime.now(UTC).isoformat(),
        "embed_model": embed_model.model_name,
        "embed_region": settings.embed_region,
        "dimensions": embed_model.additional_kwargs.get("dimensions"),
        "chunks": len(nodes),
        "max_chunk_chars": MAX_CHUNK_CHARS,
        "splitter": "ArticleTextSplitter (chunk_by_article)",
        "documents": {d["doc_id"]: d.get("sha256") for d in documents},
        "corpus_fingerprint": corpus_fingerprint(documents),
        "usage": meter.meter.as_dict(),
    }
    (staging / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if target.exists():
        shutil.rmtree(target)
    staging.rename(target)
    return manifest


def read_manifest(index_dir: str | Path) -> dict[str, Any]:
    return json.loads((Path(index_dir) / MANIFEST).read_text(encoding="utf-8"))


def chunk_digest(chunks: Iterable[tuple[int, str, str]]) -> str:
    """One document's chunks as one hash: their order, headings and text."""
    h = hashlib.sha256()
    for index, heading, text in sorted(chunks):
        h.update(f"{index}\x00{heading}\x00{text}\x01".encode())
    return h.hexdigest()


class LlamaVectorSearch:
    """`VectorSearch` over a persisted LlamaIndex index.

    Hybrid retrieval fuses BM25 and vector hits by chunk id, so a chunk id has
    to mean the same text on both sides. Only documents whose indexed chunks
    are exactly the corpus's current chunks (same order, headings and text)
    are searched. A document that changed since the build, or that the corpus
    now chunks differently, drops out of vector results until the index is
    rebuilt, and BM25 still finds it. On 2026-12-05 a change to BOE chunking
    left 83 of 96 indexed BOE documents with different chunks under the same
    ids; without this check, fusion would have joined unrelated passages.
    """

    def __init__(self, index: VectorStoreIndex, *, manifest: dict[str, Any], corpus: Corpus):
        self.index = index
        self.manifest = manifest
        self.corpus = corpus
        self.model = manifest["embed_model"]
        by_doc: dict[str, list[tuple[int, str, str]]] = {}
        for node in index.docstore.docs.values():
            meta = node.metadata
            by_doc.setdefault(meta["doc_id"], []).append(
                (
                    int(meta["chunk_index"]),
                    meta.get("heading", ""),
                    node.get_content(metadata_mode=MetadataMode.NONE),
                )
            )
        self._indexed = {doc: chunk_digest(chunks) for doc, chunks in by_doc.items()}
        self._checked: tuple[frozenset, list[str], dict[str, int]] | None = None

    def _verified(self) -> tuple[list[str], dict[str, int]]:
        """Documents whose indexed chunks match the corpus, and counts of those
        that do not. Recomputed only when the corpus's versions change."""
        docs = self.corpus.documents(limit=10**9)
        key = frozenset((d["doc_id"], str(d.get("sha256"))) for d in docs)
        if self._checked is None or self._checked[0] != key:
            ok: list[str] = []
            counts = {"not_indexed": 0, "stale": 0}
            for d in docs:
                doc_id = d["doc_id"]
                indexed = self._indexed.get(doc_id)
                if indexed is None:
                    counts["not_indexed"] += 1
                    continue
                current = chunk_digest(
                    (a["index"], a["heading"], a["text"]) for a in self.corpus.articles(doc_id)
                )
                if current == indexed:
                    ok.append(doc_id)
                else:
                    counts["stale"] += 1
            self._checked = (key, sorted(ok), counts)
        return self._checked[1], self._checked[2]

    def search(
        self,
        query: str,
        *,
        limit: int,
        since: str | None = None,
        until: str | None = None,
        language: str | None = None,
        doc_id: str | None = None,
    ) -> list[SearchHit]:
        verified, _ = self._verified()
        if not verified or (doc_id and doc_id not in verified):
            # Never drop the check for want of a value: no verified document
            # means no vector result, not an unfiltered one.
            return []
        wanted = [
            ("doc_id", FilterOperator.IN, verified),
            ("published", FilterOperator.GTE, since),
            ("published", FilterOperator.LTE, until),
            ("language", FilterOperator.EQ, language),
            ("doc_id", FilterOperator.EQ, doc_id),
        ]
        filters = [
            MetadataFilter(key=key, operator=op, value=value) for key, op, value in wanted if value
        ]

        retriever = self.index.as_retriever(
            similarity_top_k=limit, filters=MetadataFilters(filters=filters)
        )
        return [self._to_hit(n.node, n.score) for n in retriever.retrieve(query)]

    @staticmethod
    def _to_hit(node: Any, score: float | None) -> SearchHit:
        meta = node.metadata
        return SearchHit(
            doc_id=meta["doc_id"],
            chunk_index=int(meta["chunk_index"]),
            heading=meta.get("heading", ""),
            text=node.get_content(metadata_mode=MetadataMode.NONE),
            score=float(score or 0.0),
            title=meta.get("title", ""),
            published=meta.get("published", ""),
            source=meta.get("source", ""),
            language=meta.get("language", ""),
        )

    def stats(self) -> dict[str, Any]:
        verified, counts = self._verified()
        return {
            "embed_model": self.model,
            "dimensions": self.manifest.get("dimensions"),
            "chunks": self.manifest.get("chunks"),
            "built_at": self.manifest.get("built_at"),
            "documents_indexed": len(verified),
            # Not searchable by vector: never embedded, or chunked differently
            # now (changed text, or a changed chunker). `make index` fixes both.
            "documents_not_indexed": counts["not_indexed"] + counts["stale"],
            "documents_stale": counts["stale"],
        }


def load_vector_search(
    index_dir: str | Path,
    *,
    corpus: Corpus,
    settings: BedrockSettings,
    client: Any = None,
) -> LlamaVectorSearch:
    """Load a persisted index, querying it with the model it was built with."""
    from .bedrock import make_embed_model

    manifest = read_manifest(index_dir)
    if manifest.get("format") != FORMAT:
        raise ValueError(f"index format {manifest.get('format')!r}, expected {FORMAT}: rebuild")
    embed_model, _ = make_embed_model(
        settings,
        model=manifest["embed_model"],
        dimensions=manifest.get("dimensions"),
        client=client,
    )
    storage = StorageContext.from_defaults(persist_dir=str(index_dir))
    index = load_index_from_storage(storage, embed_model=embed_model)
    return LlamaVectorSearch(index, manifest=manifest, corpus=corpus)
