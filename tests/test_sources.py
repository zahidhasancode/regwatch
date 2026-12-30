"""Source tests. No network: httpx is driven by a MockTransport throughout, so
CI stays fast, free and deterministic."""

from __future__ import annotations

import json
from datetime import date

import httpx
import pytest

from regwatch.sources.base import (
    DocumentRef,
    FetchedDocument,
    RateLimiter,
    RawStore,
    backoff_delays,
)
from regwatch.sources.eurlex import (
    NEW_LEGISLATION,
    EurLexError,
    EurLexSource,
)
from regwatch.sources.extract import chunk_by_article, to_text

# A SPARQL response shaped exactly like the live one.
SPARQL_BODY = {
    "head": {"vars": ["celex", "date", "title"]},
    "results": {
        "bindings": [
            {
                "celex": {"type": "literal", "value": "32026R2593"},
                "date": {"type": "literal", "value": "2026-11-25"},
                "catalogued": {"type": "literal", "value": "2026-11-27"},
                "title": {"type": "literal", "value": "Commission Regulation (EU) 2026/2593"},
            },
            {
                "celex": {"type": "literal", "value": "32026D2611"},
                "date": {"type": "literal", "value": "2026-11-26"},
                "catalogued": {"type": "literal", "value": "2026-11-26"},
                "title": {
                    "type": "literal",
                    "value": "Commission Implementing Decision (EU) 2026/2611",
                },
            },
        ]
    },
}

XHTML = b"""<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml"><head><title>t</title>
<style>.x{color:red}</style><script>var a=1;</script></head>
<body>
<p>Having regard to the Treaty.</p>
<p>Article 1</p>
<p>This Regulation lays down rules.</p>
<p>Article 2</p>
<p>It shall apply from 1 January 2027.</p>
</body></html>"""


def make_source(handler) -> EurLexSource:
    return EurLexSource(
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        rate_limiter=RateLimiter(min_interval_s=0),
        max_attempts=3,
    )


# ------------------------------------------------------------------ discovery


def test_discover_parses_sparql_into_refs():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert "sparql" in str(request.url)
        assert request.headers["accept"] == "application/sparql-results+json"
        return httpx.Response(200, json=SPARQL_BODY)

    with make_source(handler) as src:
        refs = list(src.discover(date(2026, 11, 1), date(2026, 11, 29)))

    assert [r.doc_id for r in refs] == ["32026R2593", "32026D2611"]
    assert refs[0].published == date(2026, 11, 25)
    assert refs[0].source == "eur-lex"
    assert "CELEX:32026R2593" in refs[0].meta["eurlex_url"]
    assert "2011/833/EU" in refs[0].meta["attribution"]


def test_discover_sends_the_date_window_and_celex_filter():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = request.content.decode()
        return httpx.Response(200, json=SPARQL_BODY)

    with make_source(handler) as src:
        list(src.discover(date(2026, 10, 1), date(2026, 11, 29)))

    body = seen["body"]
    assert "2026-10-01" in body
    assert "2026-11-29" in body
    # the filter that excludes consolidated texts with future dates
    assert "3%5B0-9%5D%7B4%7D" in body or "3[0-9]{4}" in body


def test_discover_skips_malformed_rows_without_failing_the_crawl():
    body = {
        "results": {
            "bindings": [
                {"celex": {"value": "32026R0001"}},  # no date, no title
                SPARQL_BODY["results"]["bindings"][0],
            ]
        }
    }

    def handler(_r):
        return httpx.Response(200, json=body)

    with make_source(handler) as src:
        refs = list(src.discover(date(2026, 11, 1), date(2026, 11, 29)))

    assert [r.doc_id for r in refs] == ["32026R2593"]


def test_discover_rejects_a_backwards_window():
    with make_source(lambda r: httpx.Response(200, json=SPARQL_BODY)) as src:
        with pytest.raises(ValueError, match="after"):
            list(src.discover(date(2026, 11, 29), date(2026, 11, 1)))


def test_non_json_from_sparql_is_a_clear_error():
    def handler(_r):
        return httpx.Response(200, text="<html>service unavailable</html>")

    with make_source(handler) as src:
        with pytest.raises(EurLexError, match="non-JSON"):
            list(src.discover(date(2026, 11, 1), date(2026, 11, 29)))


def rows(*found: tuple[str, str, str]) -> dict:
    """A SPARQL answer of (celex, act's own date, date catalogued)."""
    return {
        "results": {
            "bindings": [
                {
                    "celex": {"value": celex},
                    "date": {"value": day},
                    "catalogued": {"value": catalogued},
                    "title": {"value": f"Title of {celex}"},
                }
                for celex, day, catalogued in found
            ]
        }
    }


def test_discover_searches_by_the_date_a_document_was_catalogued():
    """32026R2643 is dated 1 December and was catalogued on the 23rd. Searching
    by its own date, a 10-day window had closed on it before it existed."""
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["query"] = dict(httpx.QueryParams(request.content.decode()))["query"]
        return httpx.Response(200, json=rows(("32026R2643", "2026-12-01", "2026-12-23")))

    with make_source(handler) as src:
        (ref,) = src.discover(date(2026, 12, 15), date(2026, 12, 25))

    assert "cdm:work_date_creation_legacy ?catalogued" in seen["query"]
    assert 'FILTER(?catalogued >= "2026-12-15"' in seen["query"]
    assert "FILTER(?date" not in seen["query"]
    assert ref.published == date(2026, 12, 1), "the act keeps its own date"
    assert ref.meta["catalogued"] == "2026-12-23"


def test_discover_combines_the_answers_of_servers_that_disagree():
    """The endpoint answers from copies that are not in step: on 2026-12-29 the
    same query returned 15, 40 or 52 documents, and sometimes none, always as a
    normal 200."""
    old = ("32026D2838", "2026-12-18", "2026-12-21")
    new = ("32026D2862", "2026-12-17", "2026-12-23")
    answers = iter([rows(), rows(old), rows(new, old), rows(old), rows()])

    with make_source(lambda _r: httpx.Response(200, json=next(answers))) as src:
        refs = list(src.discover(date(2026, 12, 18), date(2026, 12, 28)))

    assert [r.doc_id for r in refs] == ["32026D2862", "32026D2838"], "newest first, no doubles"


def test_discover_applies_the_limit_to_the_combined_answer():
    a, b = ("32026R0001", "2026-12-18", "2026-12-21"), ("32026R0002", "2026-12-18", "2026-12-22")
    answers = iter([rows(a), rows(b), rows(a), rows(b), rows(a)])
    with make_source(lambda _r: httpx.Response(200, json=next(answers))) as src:
        src.limit = 1
        assert [r.doc_id for r in src.discover(date(2026, 12, 18), date(2026, 12, 28))] == [
            "32026R0002"
        ]


def test_discover_survives_one_bad_answer_but_not_only_bad_ones():
    good = rows(("32026D2838", "2026-12-18", "2026-12-21"))
    answers = iter([httpx.Response(400, text="bad"), *[httpx.Response(200, json=good)] * 4])
    with make_source(lambda _r: next(answers)) as src:
        assert len(list(src.discover(date(2026, 12, 18), date(2026, 12, 28)))) == 1

    with make_source(lambda _r: httpx.Response(400, text="bad")) as src:
        with pytest.raises(EurLexError, match="400"):
            list(src.discover(date(2026, 12, 18), date(2026, 12, 28)))


# ---------------------------------------------------------------------- fetch


def test_fetch_asks_for_xhtml_and_a_three_letter_language():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["accept"] = request.headers["accept"]
        seen["lang"] = request.headers["accept-language"]
        return httpx.Response(200, content=XHTML, headers={"content-type": "application/xhtml+xml"})

    ref = DocumentRef("eur-lex", "32026R2593", "t", date(2026, 11, 25), "eng", "u")
    with make_source(handler) as src:
        doc = src.fetch(ref)

    # text/html and application/xml both 404 against the live service
    assert seen["accept"] == "application/xhtml+xml"
    assert seen["lang"] == "eng"
    assert doc.content == XHTML
    assert len(doc.sha256) == 64


def test_fetch_rejects_a_format_the_service_does_not_serve():
    ref = DocumentRef("eur-lex", "X", "t", date(2026, 1, 1), "eng", "u")
    with make_source(lambda r: httpx.Response(200)) as src:
        with pytest.raises(ValueError, match="fmt must be"):
            src.fetch(ref, fmt="text/html")


def test_404_is_not_retried():
    calls = {"n": 0}

    def handler(_r):
        calls["n"] += 1
        return httpx.Response(404, text="does not hold a content datastream")

    ref = DocumentRef("eur-lex", "X", "t", date(2026, 1, 1), "eng", "u")
    with make_source(handler) as src:
        with pytest.raises(EurLexError, match="404"):
            src.fetch(ref)

    assert calls["n"] == 1, "a missing format will never appear; retrying wastes the budget"


PDF_REF = DocumentRef("eur-lex", "32026R2836", "t", date(2026, 12, 18), "eng", "u")


def pdf_only(request: httpx.Request) -> httpx.Response:
    """32026R2836 as the live service answers for it: no XHTML, and the PDF only
    under its exact type. Plain application/pdf is a 404."""
    if request.headers["accept"] == "application/pdf;type=pdfa2a":
        return httpx.Response(200, content=b"%PDF-1.7", headers={"content-type": "application/pdf"})
    return httpx.Response(404, text="does not hold a content datastream")


def test_a_document_published_only_as_pdf_can_be_fetched():
    with make_source(pdf_only) as src:
        doc = src.fetch(PDF_REF, or_pdf=True)
    assert doc.content == b"%PDF-1.7"
    assert doc.content_type == "application/pdf"


def test_the_pdf_is_only_taken_when_asked_for():
    """The caller holding the XHTML must not have it replaced by a PDF because
    one server did not find the XHTML today."""
    with make_source(pdf_only) as src:
        with pytest.raises(EurLexError, match="404"):
            src.fetch(PDF_REF)


def test_a_server_error_is_not_a_reason_to_take_the_pdf():
    def handler(request: httpx.Request) -> httpx.Response:
        assert "pdf" not in request.headers["accept"]
        return httpx.Response(503, text="busy")

    src = make_source(handler)
    src.max_attempts = 1
    with pytest.raises(EurLexError, match="failed after"):
        src.fetch(PDF_REF, or_pdf=True)


def test_a_pdf_has_no_text_rather_than_garbage():
    from regwatch.sources.extract import chunk_document

    assert chunk_document(b"%PDF-1.7\n1 0 obj <</Type /Catalog>>", doc_id="X") == ("", [])


def test_500_is_retried_then_succeeds():
    calls = {"n": 0}

    def handler(_r):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, content=XHTML)

    ref = DocumentRef("eur-lex", "X", "t", date(2026, 1, 1), "eng", "u")
    src = EurLexSource(
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        rate_limiter=RateLimiter(min_interval_s=0),
        max_attempts=4,
    )
    # backoff sleeps are real but tiny here; keep attempts low
    doc = src.fetch(ref)
    assert calls["n"] == 3
    assert doc.content == XHTML


def test_celex_pattern_excludes_consolidated_texts():
    import re

    rx = re.compile(NEW_LEGISLATION)
    assert rx.match("32026R2593")
    assert rx.match("32024R1689")
    assert not rx.match("02015L2302-20290329"), "consolidated texts carry future dates"
    assert not rx.match("62019CJ0311"), "case law is not legislation"


# ------------------------------------------------------------------ raw store


def test_raw_store_detects_change_and_deduplicates(tmp_path):
    store = RawStore(tmp_path)
    ref = DocumentRef("eur-lex", "32026R2593", "t", date(2026, 11, 25), "eng", "u")

    _, changed = store.put(FetchedDocument(ref, b"v1", "application/xhtml+xml"))
    assert changed is True

    _, changed = store.put(FetchedDocument(ref, b"v1", "application/xhtml+xml"))
    assert changed is False, "identical bytes mean nothing downstream needs to run"

    _, changed = store.put(FetchedDocument(ref, b"v2", "application/xhtml+xml"))
    assert changed is True

    assert store.get("eur-lex", "32026R2593") == b"v2"
    assert len(store.versions("eur-lex", "32026R2593")) == 2


def test_raw_store_keeps_metadata_including_the_previous_hash(tmp_path):
    store = RawStore(tmp_path)
    ref = DocumentRef("eur-lex", "32026R2593", "Title", date(2026, 11, 25), "eng", "u")
    store.put(FetchedDocument(ref, b"v1", "application/xhtml+xml"))
    store.put(FetchedDocument(ref, b"v2", "application/xhtml+xml"))

    meta = store.metadata("eur-lex", "32026R2593")
    assert meta["title"] == "Title"
    assert meta["published"] == "2026-11-25"
    assert meta["bytes"] == 2
    assert meta["previous_sha256"] is not None
    json.dumps(meta)


def test_raw_store_is_empty_for_unknown_documents(tmp_path):
    store = RawStore(tmp_path)
    assert store.current_hash("eur-lex", "nope") is None
    assert store.get("eur-lex", "nope") is None
    assert store.versions("eur-lex", "nope") == []


def test_doc_ids_with_slashes_do_not_escape_the_store(tmp_path):
    store = RawStore(tmp_path)
    ref = DocumentRef("boe", "BOE-A/2026/1", "t", date(2026, 1, 1), "spa", "u")
    path, _ = store.put(FetchedDocument(ref, b"x", "text/xml"))
    assert tmp_path in path.parents


# -------------------------------------------------------------------- extract


def test_to_text_drops_script_and_style():
    text = to_text(XHTML)
    assert "var a=1" not in text
    assert "color:red" not in text
    assert "Having regard to the Treaty." in text


def test_chunking_splits_on_articles_and_keeps_the_heading():
    chunks = chunk_by_article(to_text(XHTML), doc_id="32026R2593")
    headings = [c.heading for c in chunks]

    assert "Preamble" in headings
    assert "Article 1" in headings
    assert "Article 2" in headings

    article_1 = next(c for c in chunks if c.heading == "Article 1")
    assert article_1.text.startswith("Article 1")
    assert "lays down rules" in article_1.text
    assert "It shall apply" not in article_1.text, "articles must not bleed into each other"


def test_chunking_handles_spanish_headings():
    text = "Artículo 1\nEsta norma establece reglas.\nArtículo 2\nEntrará en vigor."
    chunks = chunk_by_article(text, doc_id="BOE-1")
    assert [c.heading for c in chunks] == ["Artículo 1", "Artículo 2"]


def test_long_article_is_split_with_overlap():
    body = "Article 1\n" + "\n".join(f"Paragraph {i} text." for i in range(500))
    chunks = chunk_by_article(body, doc_id="X", max_chars=500, overlap_chars=50)
    assert len(chunks) > 1
    assert all(len(c.text) <= 700 for c in chunks)
    assert all(c.heading == "Article 1" for c in chunks)


def test_chunking_text_without_articles_still_returns_something():
    chunks = chunk_by_article("Just a notice with no articles.", doc_id="X")
    assert len(chunks) == 1
    assert chunks[0].text.startswith("Just a notice")


def test_chunking_empty_text_is_empty():
    assert chunk_by_article("   ", doc_id="X") == []


def test_token_estimate_is_positive():
    chunks = chunk_by_article(to_text(XHTML), doc_id="X")
    assert all(c.tokens_estimate >= 1 for c in chunks)


# -------------------------------------------------------------------- backoff


def test_backoff_grows_and_is_capped():
    delays = backoff_delays(6, base=1.0, cap=10.0, jitter=False)
    assert delays == [1.0, 2.0, 4.0, 8.0, 10.0, 10.0]


def test_backoff_jitter_stays_within_bounds():
    for d in backoff_delays(5, base=1.0, cap=8.0, jitter=True):
        assert 0 <= d <= 8.0


# ------------------------------------------------------- conditional fetching


def test_fetch_sends_if_none_match_when_an_etag_is_known():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["inm"] = request.headers.get("if-none-match")
        return httpx.Response(200, content=XHTML, headers={"etag": '"Con-123"'})

    ref = DocumentRef("eur-lex", "X", "t", date(2026, 1, 1), "eng", "u")
    with make_source(handler) as src:
        doc = src.fetch(ref, etag='"Con-000"')

    assert seen["inm"] == '"Con-000"'
    assert doc.etag == '"Con-123"'


def test_304_returns_none_and_downloads_nothing():
    def handler(_r):
        return httpx.Response(304)

    ref = DocumentRef("eur-lex", "X", "t", date(2026, 1, 1), "eng", "u")
    with make_source(handler) as src:
        assert src.fetch(ref, etag='"Con-123"') is None


def test_no_conditional_header_when_no_etag_is_known():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["has_inm"] = "if-none-match" in request.headers
        return httpx.Response(200, content=XHTML)

    ref = DocumentRef("eur-lex", "X", "t", date(2026, 1, 1), "eng", "u")
    with make_source(handler) as src:
        src.fetch(ref)

    assert seen["has_inm"] is False


def test_etag_is_stored_and_read_back_for_the_next_crawl(tmp_path):
    store = RawStore(tmp_path)
    ref = DocumentRef("eur-lex", "32026R2593", "t", date(2026, 11, 25), "eng", "u")
    store.put(
        FetchedDocument(
            ref,
            b"v1",
            "application/xhtml+xml",
            etag='"Con-20261126025057000"',
            last_modified="Thu, 26 Nov 2026 01:50:57 GMT",
        )
    )

    assert store.current_etag("eur-lex", "32026R2593") == '"Con-20261126025057000"'
    meta = store.metadata("eur-lex", "32026R2593")
    assert meta["last_modified"] == "Thu, 26 Nov 2026 01:50:57 GMT"


def test_unknown_document_has_no_etag(tmp_path):
    assert RawStore(tmp_path).current_etag("eur-lex", "nope") is None


def test_metadata_is_refreshed_even_when_the_bytes_are_unchanged(tmp_path):
    """Regression: put() used to write metadata only for new blobs, so a
    document already in the store never acquired an ETag and the conditional
    re-fetch could never fire. Measured cost of the bug: 2.9 MB re-downloaded
    on every crawl that should have transferred nothing."""
    store = RawStore(tmp_path)
    ref = DocumentRef("eur-lex", "32026R2593", "t", date(2026, 11, 25), "eng", "u")

    # first fetch, before the server sent us a validator
    store.put(FetchedDocument(ref, b"same-bytes", "application/xhtml+xml"))
    assert store.current_etag("eur-lex", "32026R2593") is None

    # same bytes, but now we have an ETag — it must be persisted
    store.put(FetchedDocument(ref, b"same-bytes", "application/xhtml+xml", etag='"Con-999"'))
    assert store.current_etag("eur-lex", "32026R2593") == '"Con-999"'


# ------------------------------------------- article headings across sources

SPANISH_BOE = (
    "DISPONGO:\n"
    "Artículo 1. Objeto.\n"
    "Este real decreto regula la concesión.\n"
    "Artículo 2. Régimen jurídico aplicable.\n"
    "Esta subvención se regirá por la Ley 38/2003.\n"
)


def test_boe_headings_are_detected():
    """BOE writes 'Artículo 1.<em-space>Objeto.' on one line; EUR-Lex puts
    'Article 1' alone. Requiring end-of-line after the number found zero BOE
    articles and silently produced document-level citations instead."""
    chunks = chunk_by_article(SPANISH_BOE, doc_id="BOE-A-1")
    headings = [c.heading for c in chunks if c.heading != "Preamble"]
    assert len(headings) == 2
    assert headings[0].startswith("Artículo 1")
    assert "Objeto" in headings[0], "the article title belongs in the citation"

    art1 = next(c for c in chunks if c.heading.startswith("Artículo 1"))
    assert "concesión" in art1.text
    assert "38/2003" not in art1.text, "articles must not bleed into each other"


@pytest.mark.parametrize(
    "line",
    [
        "Article 5 of Regulation (EC) No 1907/2006 shall be amended as follows:",
        "see Article 7 below",
        "Artículo 2 del Reglamento establece que",
    ],
)
def test_prose_mentioning_an_article_is_not_a_heading(line):
    """Loosening the pattern for BOE must not promote body text into headings."""
    from regwatch.sources.extract import ARTICLE_RE

    assert ARTICLE_RE.match(line) is None


@pytest.mark.parametrize("line", ["Article 1", "Artículo 1. Objeto.", "Artículo 3.", "Article 5a"])
def test_real_headings_match(line):
    from regwatch.sources.extract import ARTICLE_RE

    assert ARTICLE_RE.match(line) is not None


# ------------------------------------------------- BOE marks its own headings

BOE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<documento fecha_actualizacion="20261203145601">
  <metadatos><identificador>BOE-A-2026-1</identificador></metadatos>
  <texto>
    <p class="parrafo_2">Artículo 1. Objeto.</p>
    <p class="parrafo_2">Disposición final primera. Entrada en vigor.</p>
    <p class="parrafo">El preámbulo explica por qué.</p>
    <p class="articulo">Artículo 1. Objeto.</p>
    <p class="parrafo">Este real decreto regula la concesión.</p>
    <table><tr><td><p class="cuerpo_tabla_izq">Artículo 192.</p></td>
    <td><p class="cuerpo_tabla_izq">Tasa por solicitud.</p></td></tr></table>
    <p class="articulo">
      Disposición final primera. Entrada en vigor.</p>
    <p class="parrafo">Entra en vigor el día siguiente.</p>
    <p class="anexo_num">ANEXO I</p>
    <p class="anexo_tit">Modelo de solicitud</p>
    <p class="parrafo">Nombre y apellidos.</p>
  </texto>
</documento>"""


def test_boe_headings_come_from_the_markup_in_document_order():
    from regwatch.sources.extract import chunk_document

    _, chunks = chunk_document(BOE_XML, doc_id="BOE-A-2026-1")
    assert [c.heading for c in chunks] == [
        "Preamble",
        "Artículo 1. Objeto.",
        "Disposición final primera. Entrada en vigor.",
        "ANEXO I",
    ]


def test_a_heading_is_found_where_it_is_marked_not_in_the_index():
    """A BOE law's index repeats every heading word for word before the
    articles. Matching the heading's words found the index entry, so each
    'article' held the next index line and the last one held the whole law."""
    from regwatch.sources.extract import chunk_document

    _, chunks = chunk_document(BOE_XML, doc_id="BOE-A-2026-1")
    by = {c.heading: c.text for c in chunks}
    assert "regula la concesión" in by["Artículo 1. Objeto."]
    assert "preámbulo" in by["Preamble"] and "Disposición final" in by["Preamble"]
    assert "Entra en vigor" not in by["Artículo 1. Objeto."]


def test_a_table_cell_naming_an_article_is_not_a_heading():
    """'Artículo 192.' in a fee table cites another law; the regex made it a
    heading of the document holding it."""
    from regwatch.sources.extract import chunk_document

    _, chunks = chunk_document(BOE_XML, doc_id="BOE-A-2026-1")
    assert not any("192" in c.heading for c in chunks)
    art1 = next(c for c in chunks if c.heading.startswith("Artículo 1"))
    assert "Artículo 192." in art1.text, "the cell stays in the article it belongs to"


def test_an_annex_is_not_filed_under_the_last_article():
    from regwatch.sources.extract import chunk_document

    _, chunks = chunk_document(BOE_XML, doc_id="BOE-A-2026-1")
    final = next(c for c in chunks if c.heading.startswith("Disposición final"))
    annex = next(c for c in chunks if c.heading == "ANEXO I")
    assert "Nombre y apellidos" in annex.text and "Modelo de solicitud" in annex.text
    assert "Nombre y apellidos" not in final.text


def test_marking_headings_does_not_change_the_text():
    from regwatch.sources.extract import boe_text

    text, spans = boe_text(BOE_XML)
    assert text == to_text(BOE_XML)
    assert all(text[a:b] == heading for a, b, heading in spans)
    assert boe_text(BOE_XML.encode()) == (text, spans), "bytes and str agree"


def test_a_boe_document_that_marks_no_headings_gets_none():
    """Guessing headings from BOE text is what produced the false ones."""
    from regwatch.sources.extract import chunk_document

    xml = BOE_XML.replace('class="articulo"', 'class="parrafo"').replace(
        'class="anexo_num"', 'class="parrafo"'
    )
    _, chunks = chunk_document(xml, doc_id="BOE-A-2026-1")
    assert {c.heading for c in chunks} == {""}


def test_xhtml_is_chunked_by_the_heading_pattern_as_before():
    from regwatch.sources.extract import chunk_document, is_boe_xml

    assert not is_boe_xml(XHTML) and is_boe_xml(BOE_XML.encode())
    text, chunks = chunk_document(XHTML, doc_id="32026R0001")
    assert text == to_text(XHTML)
    assert [c.heading for c in chunks] == [
        c.heading for c in chunk_by_article(text, doc_id="32026R0001")
    ]
