"""BOE source tests. No network: httpx MockTransport throughout.

The fixtures mirror the live response shape, including the part that makes this
source awkward — `departamento`, `epigrafe` and `item` are each sometimes an
object and sometimes a list.
"""

from __future__ import annotations

from datetime import date

import httpx
import pytest

from regwatch.sources.base import DocumentRef, RateLimiter
from regwatch.sources.boe import OBLIGATION_SECTIONS, BoeError, BoeSource, _as_list


def item(n: str, title: str) -> dict:
    return {
        "identificador": f"BOE-A-2026-{n}",
        "titulo": title,
        "url_html": f"https://www.boe.es/diario_boe/txt.php?id=BOE-A-2026-{n}",
        "url_xml": f"https://www.boe.es/diario_boe/xml.php?id=BOE-A-2026-{n}",
    }


SUMMARY = {
    "status": {"code": "200", "text": "ok"},
    "data": {
        "sumario": {
            "metadatos": {"publicacion": "BOE", "fecha_publicacion": "20261127"},
            "diario": [
                {
                    "numero": "295",
                    "seccion": [
                        {
                            "codigo": "1",
                            "nombre": "I. Disposiciones generales",
                            # a single department, as an object not a list
                            "departamento": {
                                "codigo": "9585",
                                "nombre": "MINISTERIO DE LA PRESIDENCIA",
                                "epigrafe": [
                                    {
                                        "nombre": "Protección de datos",
                                        "item": [
                                            item("24906", "Real Decreto sobre protección de datos")
                                        ],
                                    },
                                ],
                            },
                        },
                        {
                            "codigo": "3",
                            "nombre": "III. Otras disposiciones",
                            "departamento": [
                                {
                                    "codigo": "1",
                                    "nombre": "MINISTERIO DE TRABAJO",
                                    # items directly on the department, no epígrafe
                                    "item": item("24910", "Resolución sobre jornada laboral"),
                                }
                            ],
                        },
                        {
                            "codigo": "2B",
                            "nombre": "II. Autoridades y personal. - B. Oposiciones",
                            "departamento": {
                                "nombre": "MINISTERIO DE HACIENDA",
                                "epigrafe": {
                                    "nombre": "Oposiciones",
                                    "item": item("24999", "Convocatoria de plazas"),
                                },
                            },
                        },
                    ],
                }
            ],
        }
    },
}


def make_source(handler, **kw) -> BoeSource:
    return BoeSource(
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        rate_limiter=RateLimiter(min_interval_s=0),
        max_attempts=3,
        **kw,
    )


def summary_handler(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json=SUMMARY)


# ------------------------------------------------------------------ normalise


def test_as_list_handles_object_list_and_missing():
    assert _as_list({"a": 1}) == [{"a": 1}]
    assert _as_list([1, 2]) == [1, 2]
    assert _as_list(None) == []


# ------------------------------------------------------------------- discover


def test_discovery_walks_the_irregular_nesting():
    """departamento, epigrafe and item are each sometimes an object and
    sometimes a list. All four shapes have to work."""
    with make_source(summary_handler) as src:
        refs = list(src.discover(date(2026, 11, 27), date(2026, 11, 27)))

    ids = [r.doc_id for r in refs]
    assert "BOE-A-2026-24906" in ids, "department as an object, items under an epígrafe"
    assert "BOE-A-2026-24910" in ids, "department as a list, items directly on it"


def test_only_obligation_sections_are_kept():
    with make_source(summary_handler) as src:
        refs = list(src.discover(date(2026, 11, 27), date(2026, 11, 27)))

    assert "BOE-A-2026-24999" not in [r.doc_id for r in refs], (
        "section 2B is appointments and examinations, which carry no obligation "
        "on a company and would quadruple the volume"
    )
    assert {r.meta["section"] for r in refs} <= set(OBLIGATION_SECTIONS)


def test_sections_can_be_widened():
    with make_source(summary_handler, sections=("1", "2B", "3")) as src:
        ids = [r.doc_id for r in src.discover(date(2026, 11, 27), date(2026, 11, 27))]
    assert "BOE-A-2026-24999" in ids


def test_refs_carry_the_metadata_a_brief_needs():
    with make_source(summary_handler) as src:
        ref = next(iter(src.discover(date(2026, 11, 27), date(2026, 11, 27))))

    assert ref.source == "boe"
    assert ref.language == "spa"
    assert ref.published == date(2026, 11, 27)
    assert ref.url.endswith("xml.php?id=BOE-A-2026-24906"), "fetch the structured XML, not the page"
    assert ref.meta["section_name"] == "Disposiciones generales"
    assert ref.meta["department"] == "MINISTERIO DE LA PRESIDENCIA"
    assert "Boletín Oficial" in ref.meta["attribution"]


def test_a_day_with_no_bulletin_is_not_a_failure():
    """Weekends and holidays return 404. A multi-day crawl must continue."""
    calls = {"n": 0}

    def handler(_r):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(404, text="no bulletin")
        return httpx.Response(200, json=SUMMARY)

    with make_source(handler) as src:
        refs = list(src.discover(date(2026, 11, 26), date(2026, 11, 27)))

    assert refs, "the second day should still have been crawled"


def test_items_missing_required_fields_are_skipped():
    broken = {
        "data": {
            "sumario": {
                "diario": [
                    {
                        "seccion": [
                            {
                                "codigo": "1",
                                "nombre": "I",
                                "departamento": {
                                    "nombre": "X",
                                    "epigrafe": {
                                        "nombre": "Y",
                                        "item": [
                                            {
                                                "identificador": "BOE-A-1",
                                                "titulo": "ok",
                                                "url_xml": "https://x/1.xml",
                                            },
                                            {"identificador": "BOE-A-2"},  # no title, no url
                                        ],
                                    },
                                },
                            }
                        ]
                    }
                ]
            }
        }
    }
    with make_source(lambda r: httpx.Response(200, json=broken)) as src:
        ids = [r.doc_id for r in src.discover(date(2026, 11, 27), date(2026, 11, 27))]
    assert ids == ["BOE-A-1"]


def test_a_backwards_window_is_rejected():
    with make_source(summary_handler) as src:
        with pytest.raises(ValueError, match="after"):
            list(src.discover(date(2026, 11, 29), date(2026, 11, 1)))


def test_an_oversized_window_is_rejected():
    """Discovery costs one request per day, so a wide window is a decision."""
    with make_source(summary_handler, max_days=7) as src:
        with pytest.raises(ValueError, match="max_days"):
            list(src.discover(date(2026, 1, 1), date(2026, 3, 1)))


def test_one_request_per_day():
    days = {"n": 0}

    def handler(_r):
        days["n"] += 1
        return httpx.Response(200, json=SUMMARY)

    with make_source(handler) as src:
        list(src.discover(date(2026, 11, 25), date(2026, 11, 27)))

    assert days["n"] == 3


def test_non_json_summary_is_a_clear_error():
    with make_source(lambda r: httpx.Response(200, text="<html>down</html>")) as src:
        with pytest.raises(BoeError, match="not JSON"):
            list(src.discover(date(2026, 11, 27), date(2026, 11, 27)))


# ---------------------------------------------------------------------- fetch


def test_fetch_returns_the_xml():
    xml = b"<?xml version='1.0'?><documento><metadatos/></documento>"

    def handler(request: httpx.Request) -> httpx.Response:
        assert "xml.php" in str(request.url)
        return httpx.Response(200, content=xml, headers={"content-type": "application/xml"})

    ref = DocumentRef(
        "boe",
        "BOE-A-1",
        "t",
        date(2026, 11, 27),
        "spa",
        "https://www.boe.es/diario_boe/xml.php?id=BOE-A-1",
    )
    with make_source(handler) as src:
        doc = src.fetch(ref)

    assert doc.content == xml
    assert len(doc.sha256) == 64


def test_an_etag_argument_is_accepted_and_ignored():
    """BOE sends no validators, so there is nothing to make the request
    conditional on. Accepting the argument keeps the Source protocol uniform;
    pretending it worked would make a crawl look cheaper than it is."""
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["inm"] = request.headers.get("if-none-match")
        return httpx.Response(200, content=b"<x/>")

    ref = DocumentRef("boe", "BOE-A-1", "t", date(2026, 11, 27), "spa", "https://x/1.xml")
    with make_source(handler) as src:
        doc = src.fetch(ref, etag='"whatever"')

    assert seen["inm"] is None
    assert doc is not None, "never a 304, so never None"


def test_404_on_a_document_is_not_retried():
    calls = {"n": 0}

    def handler(_r):
        calls["n"] += 1
        return httpx.Response(404)

    ref = DocumentRef("boe", "BOE-A-1", "t", date(2026, 11, 27), "spa", "https://x/1.xml")
    with make_source(handler) as src:
        with pytest.raises(BoeError, match="404"):
            src.fetch(ref)
    assert calls["n"] == 1
