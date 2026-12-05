"""LangChain ingestion: the loader, the article splitter, and why the stock
splitter was not used. Skipped without the retrieval extra."""

from __future__ import annotations

import pytest

pytest.importorskip("langchain_text_splitters")

from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: E402

from regwatch.corpus import Corpus  # noqa: E402
from regwatch.retrieval.ingest import (  # noqa: E402
    ArticleTextSplitter,
    RawStoreLoader,
    load_chunks,
)
from regwatch.sources.extract import ARTICLE_RE, chunk_by_article, to_text  # noqa: E402
from retrieval_fakes import BOE_XML, BOE_XML_ID, add_boe_xml, make_store  # noqa: E402

TWO_SHORT_ARTICLES_AND_A_LONG_ONE = (
    "Preamble text.\n"
    "Article 1\nShort first article.\n"
    "Article 2\nShort second article.\n"
    "Article 3\n" + ("Long body sentence. " * 150) + "\n" + ("Second paragraph. " * 150)
)


@pytest.fixture(autouse=True)
def _isolated(offline):
    pass


@pytest.fixture
def store(tmp_path):
    return make_store(tmp_path / "raw")


def test_loader_yields_text_with_the_metadata_the_system_relies_on(store):
    docs = {d.metadata["doc_id"]: d for d in RawStoreLoader(store).lazy_load()}
    assert set(docs) == {"32026R2593", "32026D2611", "BOE-A-2026-1"}

    boe = docs["BOE-A-2026-1"].metadata
    assert boe["source"] == "boe"
    assert boe["language"] == "spa"
    assert boe["published"] == "2026-10-01"
    assert boe["section"] == "III"
    assert boe["section_name"] == "Otras disposiciones"
    assert boe["sha256"]
    assert "Los responsables del tratamiento" in docs["BOE-A-2026-1"].page_content
    assert docs["32026R2593"].metadata["section"] == ""


def test_loader_can_be_limited_to_one_source(store):
    assert {d.metadata["source"] for d in RawStoreLoader(store, source="boe").load()} == {"boe"}


def test_splitter_chunks_are_exactly_the_chunks_bm25_indexes(store):
    """Fusion joins BM25 and vector hits by chunk id, so the two must agree."""
    chunks = load_chunks(store)
    corpus = Corpus(store=store)
    bm25 = {
        f"{d['doc_id']}#{a['index']}": a["text"]
        for d in corpus.documents(limit=100)
        for a in corpus.articles(d["doc_id"])
    }
    assert {c.metadata["chunk_id"]: c.page_content for c in chunks} == bm25


def test_boe_xml_is_cut_where_the_publisher_marked_headings_as_bm25_cuts_it(store):
    """BOE marks its headings in the XML, and only the raw XML carries them.
    The regex alone cuts this document at a table cell; fusion by chunk id
    would then join unrelated passages."""
    add_boe_xml(store)
    chunks = [c for c in load_chunks(store) if c.metadata["doc_id"] == BOE_XML_ID]
    assert [c.metadata["heading"] for c in chunks] == [
        "Preamble",
        "Artículo 1. Objeto.",
        "Artículo 2. Plazos.",
        "ANEXO I",
    ]
    bm25 = [(a["heading"], a["text"]) for a in Corpus(store=store).articles(BOE_XML_ID)]
    assert [(c.metadata["heading"], c.page_content) for c in chunks] == bm25

    by_regex = [c.heading for c in chunk_by_article(to_text(BOE_XML), doc_id=BOE_XML_ID)]
    assert by_regex == ["Preamble", "Artículo 192."], "what the loader used to produce"
    assert all("heading_spans" not in c.metadata for c in chunks)


def test_every_chunk_carries_its_article_heading(store):
    by_id = {c.metadata["chunk_id"]: c for c in load_chunks(store)}
    boe = by_id["BOE-A-2026-1#1"]
    assert boe.metadata["heading"] == "Artículo 1. Objeto."
    assert boe.page_content.startswith("Artículo 1.")
    assert boe.metadata["chunk_index"] == 1
    assert by_id["32026R2593#0"].metadata["heading"] == "Preamble"


def test_a_long_article_split_in_pieces_keeps_its_heading_on_every_piece():
    splitter = ArticleTextSplitter(max_chars=2000)
    docs = splitter.create_documents([TWO_SHORT_ARTICLES_AND_A_LONG_ONE], [{"doc_id": "X"}])
    headings = [d.metadata["heading"] for d in docs]
    assert headings[:3] == ["Preamble", "Article 1", "Article 2"]
    article_3 = [d for d in docs if d.metadata["heading"] == "Article 3"]
    assert len(article_3) > 1
    assert all(d.page_content.startswith("Article 3\n") for d in article_3)


def test_split_text_alone_works_like_any_langchain_splitter():
    texts = ArticleTextSplitter().split_text(TWO_SHORT_ARTICLES_AND_A_LONG_ONE)
    assert texts[1] == "Article 1\nShort first article."


# ------------------------------------------------- why not the stock splitter


def _stock_splitter() -> RecursiveCharacterTextSplitter:
    """The closest stock configuration: the article regex (made non-capturing,
    since its capture group breaks LangChain's regex split) as the first separator."""
    heading = ARTICLE_RE.pattern.replace(r"(\d+[a-z]?)", r"(?:\d+[a-z]?)")
    return RecursiveCharacterTextSplitter(
        separators=[f"(?im:{heading})", "\n", " "],
        is_separator_regex=True,
        keep_separator="start",
        chunk_size=2000,
        chunk_overlap=100,
    )


def test_stock_splitter_merges_short_articles_into_one_uncitable_chunk():
    first = _stock_splitter().split_text(TWO_SHORT_ARTICLES_AND_A_LONG_ONE)[0]
    assert "Article 1" in first and "Article 2" in first, (
        "two articles in one chunk: it can only be cited as one of them"
    )


def test_stock_splitter_leaves_pieces_of_a_long_article_without_its_heading():
    pieces = _stock_splitter().split_text(TWO_SHORT_ARTICLES_AND_A_LONG_ONE)
    body = [p for p in pieces if "Long body sentence" in p or "Second paragraph" in p]
    assert body and not any("Article 3" in p for p in body)
