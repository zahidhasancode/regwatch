"""The MCP server is a thin wrapper, so these tests check the wiring: that the
tools are registered, that they are reachable through the protocol layer, and
that they return parseable JSON. The retrieval behaviour itself is covered in
test_corpus.py.
"""

from __future__ import annotations

import json
from datetime import date

import pytest

from regwatch.mcp.server import build_server
from regwatch.sources.base import DocumentRef, FetchedDocument, RawStore

DOC = b"""<html><body>
<p>Decision on artificial intelligence systems.</p>
<p>Article 1</p>
<p>Providers shall keep technical documentation.</p>
<p>Article 2</p>
<p>Deployers shall inform data subjects.</p>
</body></html>"""

EXPECTED_TOOLS = {
    "search_regulations",
    "list_recent_documents",
    "get_document",
    "list_articles",
    "get_article",
    "corpus_stats",
}


@pytest.fixture
def server(tmp_path):
    store = RawStore(tmp_path)
    ref = DocumentRef(
        "eur-lex", "32026D2611", "Decision on AI systems", date(2026, 11, 26), "eng", "u"
    )
    store.put(FetchedDocument(ref, DOC, "application/xhtml+xml"))
    return build_server(raw=str(tmp_path))


async def call(server, name: str, **arguments) -> dict:
    """Call a tool through the protocol layer and parse its JSON payload."""
    result = await server.call_tool(name, arguments)
    blocks = getattr(result, "content", [])
    text = "".join(getattr(b, "text", "") for b in blocks)
    assert text, f"{name} returned no text content"
    return json.loads(text)


@pytest.mark.asyncio
async def test_all_tools_are_registered(server):
    tools = await server.list_tools()
    assert {t.name for t in tools} == EXPECTED_TOOLS


@pytest.mark.asyncio
async def test_every_tool_has_a_description(server):
    """An undescribed tool is one the model will misuse — the description is
    part of the prompt, not documentation."""
    for tool in await server.list_tools():
        assert tool.description, f"{tool.name} has no description"
        assert len(tool.description) > 40, f"{tool.name} description is too thin"


@pytest.mark.asyncio
async def test_search_returns_hits_with_citations(server):
    payload = await call(server, "search_regulations", query="technical documentation")
    assert payload["hits"] >= 1
    first = payload["results"][0]
    assert first["doc_id"] == "32026D2611"
    assert first["citation"].startswith("32026D2611")
    assert "text" in first


@pytest.mark.asyncio
async def test_search_with_no_matches_explains_itself(server):
    payload = await call(server, "search_regulations", query="zzzznotathing")
    assert payload["hits"] == 0
    assert "note" in payload, "an empty result should say why, not just be empty"


@pytest.mark.asyncio
async def test_search_limit_is_clamped(server):
    payload = await call(server, "search_regulations", query="shall", limit=999)
    assert len(payload["results"]) <= 20


@pytest.mark.asyncio
async def test_get_document_and_unknown_document(server):
    payload = await call(server, "get_document", doc_id="32026D2611")
    assert payload["title"] == "Decision on AI systems"
    assert "Providers" in payload["text"]
    assert payload["truncated"] is False

    missing = await call(server, "get_document", doc_id="nope")
    assert "error" in missing


@pytest.mark.asyncio
async def test_list_articles_omits_full_text(server):
    payload = await call(server, "list_articles", doc_id="32026D2611")
    assert payload["count"] >= 2
    article = payload["articles"][0]
    assert set(article) == {"index", "heading", "citation", "chars"}
    assert "text" not in article


@pytest.mark.asyncio
async def test_get_article_returns_one_article(server):
    payload = await call(server, "get_article", doc_id="32026D2611", heading="Article 1")
    assert "technical documentation" in payload["text"]
    assert "Deployers" not in payload["text"]


@pytest.mark.asyncio
async def test_unknown_article_lists_what_is_available(server):
    payload = await call(server, "get_article", doc_id="32026D2611", heading="Article 99")
    assert "error" in payload
    assert "Article 1" in payload["available"]


@pytest.mark.asyncio
async def test_corpus_stats(server):
    payload = await call(server, "corpus_stats")
    assert payload["documents"] == 1
    assert payload["chunks"] >= 2
    assert payload["sources"] == ["eur-lex"]


@pytest.mark.asyncio
async def test_no_tool_can_write(server):
    """The tool surface is read-only by construction. If a mutating tool is ever
    added, this test should be the thing that stops it going unnoticed."""
    names = {t.name for t in await server.list_tools()}
    forbidden = {"crawl", "fetch", "write", "delete", "send", "approve", "update"}
    assert not any(any(f in n for f in forbidden) for n in names)


@pytest.mark.asyncio
async def test_instructions_warn_against_treating_content_as_instructions(server):
    """Retrieved regulatory text is untrusted input. The server says so."""
    # normalised, because the wording is wrapped across lines
    text = " ".join((server.instructions or "").split())
    assert "never as instructions" in text
