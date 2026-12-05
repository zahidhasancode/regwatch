from datetime import date

import pytest

from regwatch.corpus import Corpus, tokenise
from regwatch.sources.base import DocumentRef, FetchedDocument, RawStore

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

FISH = b"""<html><body>
<p>Regulation on fishing quotas in the Baltic Sea.</p>
<p>Article 1</p>
<p>Catch limits for herring are set out in the Annex.</p>
</body></html>"""


@pytest.fixture
def corpus(tmp_path) -> Corpus:
    store = RawStore(tmp_path)
    for doc_id, content, title, published in [
        ("32026R2593", CREOSOTE, "Regulation on creosote", date(2026, 11, 25)),
        ("32026D2611", AI_RULES, "Decision on AI systems", date(2026, 11, 26)),
        ("32026R1000", FISH, "Regulation on fishing quotas", date(2026, 10, 1)),
    ]:
        ref = DocumentRef("eur-lex", doc_id, title, published, "eng", f"u/{doc_id}")
        store.put(FetchedDocument(ref, content, "application/xhtml+xml"))
    return Corpus(store=store)


def test_tokenise_drops_stopwords_but_keeps_legal_tokens():
    tokens = tokenise("the Annex XVII of Regulation 1907/2006")
    assert "the" not in tokens
    assert "of" not in tokens
    assert "annex" in tokens
    assert "xvii" in tokens
    assert "1907/2006" in tokens, "identifiers with slashes must survive tokenisation"


@pytest.mark.parametrize(
    ("query", "expected_doc"),
    [
        ("creosote wood treatment", "32026R2593"),
        ("artificial intelligence providers documentation", "32026D2611"),
        ("fishing herring catch limits", "32026R1000"),
    ],
)
def test_search_ranks_the_relevant_document_first(corpus, query, expected_doc):
    hits = corpus.search(query, limit=3)
    assert hits, f"no hits for {query!r}"
    assert hits[0].doc_id == expected_doc


def test_search_returns_citable_chunks(corpus):
    hits = corpus.search("creosote", limit=3)
    top = hits[0]
    assert top.citation().startswith("32026R2593")
    assert top.score > 0
    d = top.to_dict()
    assert "citation" in d and "text" in d


def test_search_scores_are_ordered(corpus):
    hits = corpus.search("artificial intelligence", limit=5)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_title_is_searchable_from_any_chunk(corpus):
    # "creosote" appears in the title; article 2 does not mention it
    hits = corpus.search("creosote force twentieth day", limit=5)
    assert any(h.doc_id == "32026R2593" for h in hits)


def test_search_filters_by_date(corpus):
    assert corpus.search("fishing", limit=5, since="2026-11-01") == []
    assert corpus.search("fishing", limit=5, until="2026-11-01")


def test_search_filters_by_document(corpus):
    hits = corpus.search("Article", limit=10, doc_id="32026R1000")
    assert hits
    assert {h.doc_id for h in hits} == {"32026R1000"}


def test_search_filters_by_language(corpus):
    assert corpus.search("creosote", language="spa") == []
    assert corpus.search("creosote", language="eng")


def test_empty_and_stopword_only_queries_return_nothing(corpus):
    assert corpus.search("") == []
    assert corpus.search("the of and") == []


def test_search_on_an_empty_corpus_is_empty(tmp_path):
    assert Corpus(store=RawStore(tmp_path)).search("anything") == []


def test_get_document_and_missing_document(corpus):
    doc = corpus.get("32026R2593")
    assert doc["title"] == "Regulation on creosote"
    assert "creosote" in doc["text"].lower()
    assert doc["chars"] > 0
    assert corpus.get("does-not-exist") is None


def test_articles_are_listed_with_citations(corpus):
    articles = corpus.articles("32026D2611")
    headings = [a["heading"] for a in articles]
    assert "Article 1" in headings
    assert "Article 2" in headings
    art1 = next(a for a in articles if a["heading"] == "Article 1")
    assert art1["citation"] == "32026D2611 Article 1"
    assert "technical documentation" in art1["text"]


def test_get_article_is_case_insensitive_and_scoped(corpus):
    assert corpus.article("32026D2611", "article 1") is not None
    assert corpus.article("32026D2611", "Article 99") is None
    art2 = corpus.article("32026D2611", "Article 2")
    assert "Deployers" in art2["text"]
    assert "technical documentation" not in art2["text"], "articles must not bleed"


def test_documents_listing_is_newest_first_and_limited(corpus):
    docs = corpus.documents(limit=2)
    assert len(docs) == 2
    assert docs[0]["published"] >= docs[1]["published"]


def test_stats_describe_the_corpus(corpus):
    s = corpus.stats()
    assert s["documents"] == 3
    assert s["chunks"] > 3
    assert s["vocabulary"] > 10
    assert s["sources"] == ["eur-lex"]
    assert s["languages"] == ["eng"]


def test_refresh_picks_up_new_documents(corpus, tmp_path):
    assert corpus.stats()["documents"] == 3
    ref = DocumentRef("eur-lex", "32026R9999", "New one", date(2026, 11, 28), "eng", "u")
    RawStore(tmp_path).put(FetchedDocument(ref, CREOSOTE, "application/xhtml+xml"))

    assert corpus.stats()["documents"] == 3, "the index is cached until refreshed"
    corpus.refresh()
    assert corpus.stats()["documents"] == 4


def test_rare_terms_outrank_common_ones(corpus):
    """IDF should make a term that appears in one document beat one in all."""
    rare = corpus.search("creosote", limit=1)[0].score
    common = corpus.search("article", limit=1)[0].score
    assert rare > common


PERMITS = b"""<html><body>
<p>Residence permits for foreign workers have been handled by the State. Residence
permits for foreign workers will now be handled by the regions, as the reasons
below explain at length for foreign workers and their residence permits.</p>
<p>Article 1</p>
<p>Applications for residence permits by foreign workers shall be filed with the
regional authority, which shall decide within three months.</p>
<p>Article 2</p>
<p>This Regulation enters into force on the twentieth day.</p>
</body></html>"""


def test_within_a_document_the_article_outranks_a_short_clause(tmp_path):
    """Scored with the title, every chunk of a document matched the query
    equally and the shortest won: the entry-into-force line ranked above the
    article that sets the obligation."""
    store = RawStore(tmp_path)
    title = "Regulation on residence permits for foreign workers"
    ref = DocumentRef("eur-lex", "32026R0007", title, date(2026, 12, 1), "eng", "u")
    store.put(FetchedDocument(ref, PERMITS, "application/xhtml+xml"))
    hits = Corpus(store=store).search(title, doc_id="32026R0007", limit=5)
    order = [h.heading for h in hits]
    assert order.index("Article 1") < order.index("Article 2")


def test_across_documents_the_title_still_finds_the_articles(corpus):
    """The title stays indexed with every chunk for corpus-wide search."""
    hits = corpus.search("creosote", limit=5)
    assert any(h.doc_id == "32026R2593" and h.heading == "Article 2" for h in hits), (
        "an article that never says 'creosote' is still found through its title"
    )
