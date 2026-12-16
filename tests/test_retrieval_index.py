"""The LlamaIndex index and the Bedrock integrations, driven by fake boto3
clients: the real integration code runs, request formatting included, with no
network and no cost. Skipped without the retrieval extra."""

from __future__ import annotations

import json
from datetime import date

import pytest

pytest.importorskip("llama_index.core")
pytest.importorskip("llama_index.embeddings.bedrock")
pytest.importorskip("llama_index.postprocessor.bedrock_rerank")

from botocore.exceptions import EndpointConnectionError  # noqa: E402
from llama_index.core.schema import MetadataMode, NodeRelationship  # noqa: E402

from regwatch.corpus import Corpus  # noqa: E402
from regwatch.retrieval import (  # noqa: E402
    BedrockSettings,
    HybridRetriever,
    RerankRetriever,
    build_retriever,
)
from regwatch.retrieval.bedrock import BedrockReranker, make_embed_model  # noqa: E402
from regwatch.retrieval.index import (  # noqa: E402
    build_index,
    estimate,
    load_vector_search,
    nodes_from_store,
    read_manifest,
)
from regwatch.sources.base import DocumentRef, FetchedDocument  # noqa: E402
from regwatch.telemetry import MemorySink, Recorder, cost_usd  # noqa: E402
from retrieval_fakes import FakeBedrockRuntime, FakeRerankAPI, make_store  # noqa: E402

SETTINGS = BedrockSettings(dimensions=256)
TITAN = SETTINGS.embed_model


@pytest.fixture(autouse=True)
def _isolated(offline):
    pass


@pytest.fixture
def store(tmp_path):
    return make_store(tmp_path / "raw")


@pytest.fixture
def corpus(store) -> Corpus:
    return Corpus(store=store)


@pytest.fixture
def built(store, tmp_path):
    """An index built through the real LlamaIndex + BedrockEmbedding code."""
    client = FakeBedrockRuntime()
    embed_model, meter = make_embed_model(SETTINGS, client=client)
    nodes = nodes_from_store(store)
    manifest = build_index(
        nodes,
        embed_model=embed_model,
        meter=meter,
        persist_dir=tmp_path / "index",
        settings=SETTINGS,
        documents=list(store.iter_documents()),
    )
    return {"dir": tmp_path / "index", "manifest": manifest, "client": client, "nodes": nodes}


def vector_for(built, corpus, client=None):
    return load_vector_search(
        built["dir"], corpus=corpus, settings=SETTINGS, client=client or FakeBedrockRuntime()
    )


# -------------------------------------------------------------------- nodes


def test_nodes_carry_the_chunk_id_and_metadata(store):
    nodes = {n.node_id: n for n in nodes_from_store(store)}
    node = nodes["BOE-A-2026-1#1"]
    meta = node.metadata
    assert (meta["source"], meta["language"], meta["published"]) == ("boe", "spa", "2026-10-01")
    assert meta["section"] == "III"
    assert meta["heading"] == "Artículo 1. Objeto."
    assert node.relationships[NodeRelationship.SOURCE].node_id == "BOE-A-2026-1"


def test_only_the_title_is_embedded_with_the_text(store):
    node = next(n for n in nodes_from_store(store) if n.node_id == "32026R2593#1")
    embedded = node.get_content(metadata_mode=MetadataMode.EMBED)
    assert embedded.startswith("title: Regulation on creosote")
    assert "Article 1\nCreosote shall not" in embedded
    for hidden in ("sha256", "published", "section", "chunk_id", "url"):
        assert f"{hidden}:" not in embedded


def test_estimate_prices_the_embedding_before_any_call(store):
    nodes = nodes_from_store(store)
    est = estimate(nodes, model=TITAN)
    assert est["chunks"] == len(nodes)
    assert est["tokens_estimate"] > 0
    assert est["cost_estimate_usd"] == pytest.approx(
        cost_usd(TITAN, tokens_in=est["tokens_estimate"]), abs=1e-6
    )


# -------------------------------------------------------------------- build


def test_build_sends_titan_v2_requests_and_records_reported_usage(built):
    client, manifest = built["client"], built["manifest"]
    assert len(client.requests) == len(built["nodes"]), "one call per chunk"
    first = client.requests[0]
    assert first["modelId"] == "amazon.titan-embed-text-v2:0"
    assert first["dimensions"] == 256 and first["normalize"] is True
    assert first["inputText"].startswith("title: ")

    usage = manifest["usage"]
    assert usage["calls"] == len(built["nodes"])
    assert usage["tokens"] > 0
    assert usage["cost_usd"] == pytest.approx(cost_usd(TITAN, tokens_in=usage["tokens"]), abs=1e-6)


def test_build_writes_a_manifest_that_pins_model_and_corpus(built):
    manifest = read_manifest(built["dir"])
    assert manifest["embed_model"] == TITAN
    assert manifest["dimensions"] == 256
    assert manifest["chunks"] == len(built["nodes"])
    assert set(manifest["documents"]) == {"32026R2593", "32026D2611", "BOE-A-2026-1"}
    assert not (built["dir"].parent / "index.building").exists()


def test_a_build_over_budget_stops_and_leaves_no_index(store, tmp_path):
    from regwatch.retrieval.metering import BudgetExceeded

    client = FakeBedrockRuntime()
    embed_model, meter = make_embed_model(SETTINGS, client=client, budget_usd=1e-9)
    with pytest.raises(BudgetExceeded):
        build_index(
            nodes_from_store(store),
            embed_model=embed_model,
            meter=meter,
            persist_dir=tmp_path / "index",
            settings=SETTINGS,
            documents=list(store.iter_documents()),
        )
    assert len(client.requests) == 1, "one call over the budget at most"
    assert not (tmp_path / "index").exists()


# ------------------------------------------------------------------- search


def test_vector_search_returns_citable_hits(built, corpus):
    hits = vector_for(built, corpus).search("creosote treatment of wood", limit=3)
    assert hits[0].doc_id == "32026R2593"
    assert hits[0].citation().startswith("32026R2593 ")
    assert "title:" not in hits[0].text, "the hit text is the chunk, not the embed string"
    assert hits == sorted(hits, key=lambda h: h.score, reverse=True)


@pytest.mark.parametrize(
    ("filters", "allowed"),
    [
        ({"doc_id": "32026D2611"}, {"32026D2611"}),
        ({"language": "spa"}, {"BOE-A-2026-1"}),
        ({"since": "2026-11-26"}, {"32026D2611"}),
        ({"until": "2026-10-31"}, {"BOE-A-2026-1"}),
    ],
)
def test_vector_search_applies_the_same_filters_as_bm25(built, corpus, filters, allowed):
    hits = vector_for(built, corpus).search("shall", limit=10, **filters)
    assert hits and {h.doc_id for h in hits} <= allowed


def test_a_document_changed_since_the_build_drops_out_of_vector_results(built, store, corpus):
    ref = DocumentRef(
        "eur-lex", "32026R2593", "Regulation on creosote", date(2026, 11, 25), "eng", "u"
    )
    store.put(FetchedDocument(ref, b"<p>Article 1</p><p>Rewritten text.</p>", "text/html"))
    corpus.refresh()

    vector = vector_for(built, corpus)
    assert not any(h.doc_id == "32026R2593" for h in vector.search("creosote", limit=10))
    assert vector.stats()["documents_not_indexed"] == 1
    assert vector.stats()["documents_stale"] == 1


def test_a_document_indexed_with_other_chunks_than_the_corpus_is_not_searched(
    store, corpus, tmp_path
):
    """Fusion joins on chunk ids, so an id must mean the same text on both
    sides. Here one document's chunks were cut differently when indexed (as
    BOE's were, before its marked headings were used); it is left out."""
    nodes = nodes_from_store(store)
    for node in nodes:
        if node.metadata["doc_id"] == "32026D2611":
            node.set_content(node.get_content() + " (as an older chunker cut it)")
    embed_model, meter = make_embed_model(SETTINGS, client=FakeBedrockRuntime())
    build_index(
        nodes,
        embed_model=embed_model,
        meter=meter,
        persist_dir=tmp_path / "stale-index",
        settings=SETTINGS,
        documents=list(store.iter_documents()),
    )
    vector = load_vector_search(
        tmp_path / "stale-index", corpus=corpus, settings=SETTINGS, client=FakeBedrockRuntime()
    )

    assert vector.search("artificial intelligence providers", limit=5, doc_id="32026D2611") == []
    assert not any(h.doc_id == "32026D2611" for h in vector.search("shall", limit=10))
    assert vector.search("creosote", limit=3)[0].doc_id == "32026R2593"
    stats = vector.stats()
    assert (stats["documents_indexed"], stats["documents_stale"]) == (2, 1)

    hybrid = HybridRetriever(corpus, vector).search("artificial intelligence", limit=3)
    assert hybrid[0].doc_id == "32026D2611", "BM25 still finds it"


def test_with_no_document_verified_vector_search_returns_nothing(built, tmp_path):
    """An empty filter must not become no filter."""
    from regwatch.sources.base import RawStore

    other = Corpus(store=RawStore(tmp_path / "empty"))
    assert vector_for(built, other).search("creosote", limit=3) == []


def test_query_embedding_is_metered_inside_a_run(built, corpus):
    sink = MemorySink()
    rec = Recorder(sink)
    vector = vector_for(built, corpus)
    with rec.run("q1"):
        vector.search("creosote", limit=3)
    step = next(s for s in sink.runs[0].steps if s.name == "retrieve:embed")
    assert step.model == TITAN and step.tokens_in == 1
    assert sink.runs[0].cost_usd > 0


# ------------------------------------------------------------------- rerank


def test_reranker_sends_a_bedrock_rerank_request_and_reorders(corpus):
    api = FakeRerankAPI()
    reranker = BedrockReranker(SETTINGS, client=api)
    candidates = corpus.search("shall", limit=5)
    ranked = reranker.rerank("creosote wood", candidates, top_n=2)

    config = api.requests[0]["config"]["bedrockRerankingConfiguration"]
    assert config["modelConfiguration"]["modelArn"] == (
        "arn:aws:bedrock:eu-central-1::foundation-model/amazon.rerank-v1:0"
    )
    assert config["numberOfResults"] == 2
    assert len(api.requests[0]["sources"]) == len(candidates)
    assert len(ranked) == 2
    assert ranked[0].doc_id == "32026R2593"
    assert reranker.client.meter.search_units == 1


# --------------------------------------------------------------- end to end


def test_hybrid_rerank_end_to_end_records_embed_and_rerank_costs(built, corpus):
    retriever = build_retriever(
        "hybrid+rerank",
        corpus,
        vector=vector_for(built, corpus),
        reranker=BedrockReranker(SETTINGS, client=FakeRerankAPI()),
        strict=True,
    )
    assert isinstance(retriever, RerankRetriever)
    sink = MemorySink()
    rec = Recorder(sink)
    with rec.run("doc"):
        hits = retriever.search("creosote treatment of wood", limit=3)

    assert hits[0].doc_id == "32026R2593"
    costs = sink.runs[0].cost_by_step()
    assert costs["retrieve:embed"] > 0
    assert costs["retrieve:rerank"] == pytest.approx(0.001)


def test_build_retriever_loads_a_built_index_from_disk(built, corpus):
    retriever = build_retriever("vector", corpus, index_dir=built["dir"], settings=SETTINGS)
    assert retriever.vector is not None and retriever.unavailable is None
    assert retriever.describe()["embed_model"] == TITAN


def test_bedrock_unreachable_falls_back_to_bm25(built, corpus):
    down = FakeBedrockRuntime(fail=EndpointConnectionError(endpoint_url="https://bedrock"))
    retriever = HybridRetriever(corpus, vector_for(built, corpus, client=down))
    query = "creosote wood"
    assert retriever.search(query, limit=3) == corpus.search(query, limit=3)
    assert "EndpointConnectionError" in retriever.last_fallbacks[0]


def test_a_corrupt_index_is_a_fallback_not_a_crash(built, corpus):
    (built["dir"] / "docstore.json").write_text("{not json", encoding="utf-8")
    retriever = build_retriever("hybrid", corpus, index_dir=built["dir"], settings=SETTINGS)
    assert retriever.search("creosote", limit=2) == corpus.search("creosote", limit=2)
    assert "could not load the index" in retriever.last_fallbacks[0]
    assert json.loads((built["dir"] / "manifest.json").read_text())["chunks"]
