"""Fakes for the retrieval tests: no AWS account, no network, no cost.

Two levels:

* `FakeBedrockRuntime` and `FakeRerankAPI` stand in for the boto3 clients, so
  the real LlamaIndex integrations run end to end, request formatting included.
* `FakeVectorSearch` and `FakeReranker` stand in for whole components, so the
  variant logic is tested in the core CI job without the retrieval extra.

The fake embedding is a hashed bag of words: texts sharing words are close, so
rankings are meaningful and deterministic.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
from dataclasses import replace
from datetime import date
from typing import Any

from regwatch.corpus import Corpus, SearchHit
from regwatch.sources.base import DocumentRef, FetchedDocument, RawStore

_WORD = re.compile(r"\w+", re.UNICODE)

CREOSOTE = b"""<html><body>
<p>Commission Regulation amending Annex XVII as regards creosote.</p>
<p>Article 1</p>
<p>Creosote shall not be placed on the market for treatment of wood.</p>
<p>Article 2</p>
<p>This Regulation enters into force on the twentieth day.</p>
</body></html>"""

AI_RULES = b"""<html><body>
<p>Decision on artificial intelligence systems and personal data processing.</p>
<p>Article 1</p>
<p>Providers of artificial intelligence systems shall keep technical documentation.</p>
<p>Article 2</p>
<p>Deployers shall inform data subjects about automated processing.</p>
</body></html>"""

BOE_ES = """<html><body>
<p>Resolución sobre protección de datos personales.</p>
<p>Artículo 1. Objeto.</p>
<p>Los responsables del tratamiento informarán a los interesados.</p>
<p>Artículo 2. Entrada en vigor.</p>
<p>La presente resolución entra en vigor al día siguiente.</p>
</body></html>""".encode()


def make_store(root) -> RawStore:
    store = RawStore(root)
    docs = [
        (
            "eur-lex",
            "32026R2593",
            CREOSOTE,
            "Regulation on creosote",
            date(2026, 11, 25),
            "eng",
            {},
        ),
        (
            "eur-lex",
            "32026D2611",
            AI_RULES,
            "Decision on AI systems",
            date(2026, 11, 26),
            "eng",
            {},
        ),
        (
            "boe",
            "BOE-A-2026-1",
            BOE_ES,
            "Resolución sobre protección de datos",
            date(2026, 10, 1),
            "spa",
            {"section": "III", "section_name": "Otras disposiciones"},
        ),
    ]
    for source, doc_id, content, title, published, lang, meta in docs:
        ref = DocumentRef(source, doc_id, title, published, lang, f"u/{doc_id}", meta=meta)
        store.put(FetchedDocument(ref, content, "application/xhtml+xml"))
    return store


BOE_XML_ID = "BOE-A-2026-9"

#: A BOE XML document as the API serves it: an index that repeats the article
#: headings, a table cell that looks like one, and headings the publisher
#: marked. Cut by the regex alone, it gives different chunks than the corpus.
BOE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<documento fecha_actualizacion="20261203145601">
  <metadatos><identificador>BOE-A-2026-9</identificador></metadatos>
  <texto>
    <p class="parrafo_2">Artículo 1. Objeto.</p>
    <p class="parrafo_2">Artículo 2. Plazos.</p>
    <p class="parrafo">El preámbulo explica la finalidad de la norma.</p>
    <p class="articulo">Artículo 1. Objeto.</p>
    <p class="parrafo">Este real decreto regula los sistemas de inteligencia artificial.</p>
    <table><tr><td><p class="cuerpo_tabla_izq">Artículo 192.</p></td>
    <td><p class="cuerpo_tabla_izq">Tasa por solicitud.</p></td></tr></table>
    <p class="articulo">Artículo 2. Plazos.</p>
    <p class="parrafo">Las solicitudes se presentarán en el plazo de un mes.</p>
    <p class="anexo_num">ANEXO I</p>
    <p class="parrafo">Modelo de solicitud.</p>
  </texto>
</documento>""".encode()


def add_boe_xml(store: RawStore) -> RawStore:
    """Add `BOE_XML` to a store made by `make_store`."""
    ref = DocumentRef(
        "boe",
        BOE_XML_ID,
        "Real Decreto sobre sistemas de inteligencia artificial",
        date(2026, 11, 27),
        "spa",
        f"u/{BOE_XML_ID}",
        meta={"section": "1", "section_name": "Disposiciones generales"},
    )
    store.put(FetchedDocument(ref, BOE_XML, "application/xml"))
    return store


# ------------------------------------------------------------- embeddings


def words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def hashed_vector(text: str, dims: int) -> list[float]:
    vec = [0.0] * dims
    for w in words(text):
        h = int(hashlib.sha256(w.encode()).hexdigest(), 16)
        vec[h % dims] += 1.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


class FakeBedrockRuntime:
    """`invoke_model` as Titan Text Embeddings v2 answers it."""

    def __init__(self, fail: Exception | None = None):
        self.fail = fail
        self.requests: list[dict[str, Any]] = []

    def invoke_model(self, *, body, modelId, **kwargs):
        if self.fail is not None:
            raise self.fail
        request = json.loads(body)
        self.requests.append({"modelId": modelId, **request})
        dims = int(request.get("dimensions", 1024))
        text = request["inputText"]
        payload = {
            "embedding": hashed_vector(text, dims),
            "inputTextTokenCount": len(words(text)),
            "embeddingsByType": {},
        }
        return {"body": io.BytesIO(json.dumps(payload).encode()), "contentType": "application/json"}


class FakeRerankAPI:
    """`bedrock-agent-runtime.rerank`, scoring by word overlap with the query."""

    def __init__(self, fail: Exception | None = None):
        self.fail = fail
        self.requests: list[dict[str, Any]] = []

    def rerank(self, *, queries, sources, rerankingConfiguration):
        if self.fail is not None:
            raise self.fail
        self.requests.append(
            {"queries": queries, "sources": sources, "config": rerankingConfiguration}
        )
        query = set(words(queries[0]["textQuery"]["text"]))
        scored = []
        for i, src in enumerate(sources):
            doc = set(words(src["inlineDocumentSource"]["textDocument"]["text"]))
            scored.append((len(query & doc) / (len(query) or 1), i))
        scored.sort(key=lambda t: (-t[0], t[1]))
        n = rerankingConfiguration["bedrockRerankingConfiguration"]["numberOfResults"]
        return {"results": [{"index": i, "relevanceScore": s} for s, i in scored[:n]]}


# ------------------------------------------------------------- components


class FakeVectorSearch:
    """Cosine over hashed bags of words, over the corpus's own chunks."""

    model = "fake-embed"

    def __init__(self, corpus: Corpus, *, fail: Exception | None = None, dims: int = 256):
        self.corpus = corpus
        self.fail = fail
        self.calls = 0
        self.dims = dims
        self.hits: list[tuple[list[float], SearchHit]] = []
        for doc in corpus.documents(limit=10**6):
            for a in corpus.articles(doc["doc_id"]):
                hit = SearchHit(
                    doc_id=doc["doc_id"],
                    chunk_index=a["index"],
                    heading=a["heading"],
                    text=a["text"],
                    score=0.0,
                    title=doc["title"],
                    published=doc["published"],
                    source=doc["source"],
                    language=doc["language"],
                )
                self.hits.append((hashed_vector(f"{doc['title']} {a['text']}", dims), hit))

    def search(self, query, *, limit, since=None, until=None, language=None, doc_id=None):
        self.calls += 1
        if self.fail is not None:
            raise self.fail
        q = hashed_vector(query, self.dims)
        out = []
        for vec, hit in self.hits:
            if since and hit.published < since or until and hit.published > until:
                continue
            if language and hit.language != language or doc_id and hit.doc_id != doc_id:
                continue
            out.append(replace(hit, score=cosine(q, vec)))
        out.sort(key=lambda h: h.score, reverse=True)
        return out[:limit]

    def stats(self):
        return {"embed_model": self.model, "chunks": len(self.hits)}


class FakeReranker:
    """Reverses the candidates, so its effect is unmistakable in a test."""

    model = "fake-rerank"

    def __init__(self, fail: Exception | None = None):
        self.fail = fail
        self.calls: list[tuple[str, list[SearchHit], int]] = []

    def rerank(self, query, hits, *, top_n):
        self.calls.append((query, list(hits), top_n))
        if self.fail is not None:
            raise self.fail
        return [replace(h, score=float(i)) for i, h in enumerate(reversed(hits))][:top_n]
