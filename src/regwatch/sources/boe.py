"""Boletín Oficial del Estado, via the official open-data API.

Verified against the live service on 2026-11-29.

* **Discovery** — `GET https://boe.es/datosabiertos/api/boe/sumario/YYYYMMDD`
  with `Accept: application/json`, one call per published day. The summary
  nests as `sumario → diario → seccion → departamento → epigrafe → item`, and
  the nesting is irregular: `departamento`, `epigrafe` and `item` are each
  sometimes a dict and sometimes a list, so everything is normalised on the way
  through rather than indexed into.

* **Content** — each item carries `url_xml`, which is the structured version
  and far better than scraping the HTML page. The document XML adds `rango`
  (Real Decreto, Orden, Resolución), the issuing department and
  `fecha_actualizacion`.

Two differences from EUR-Lex that change the design:

* **No ETag and no Last-Modified.** Conditional fetching is not available, so
  an unchanged document cannot be skipped before downloading it. Change
  detection still works — the store hashes the bytes — but the saving is in
  processing, not transfer. Instead, a day already crawled is skipped outright,
  because a published BOE day does not gain new items.
* **Sections matter.** Only section I (general provisions) and III (other
  provisions) carry obligations. II is appointments and examinations, V is
  tenders and notices. Crawling all of them would quadruple the volume with
  material no compliance brief would ever cite.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import httpx

from .base import DocumentRef, FetchedDocument, RateLimiter, backoff_delays

logger = logging.getLogger(__name__)

SUMMARY_URL = "https://boe.es/datosabiertos/api/boe/sumario/{yyyymmdd}"

ATTRIBUTION = (
    "Source: Agencia Estatal Boletín Oficial del Estado. "
    "Reused under the terms of the BOE open-data service."
)

#: Sections that carry obligations on a company. See the module docstring.
OBLIGATION_SECTIONS = ("1", "3")

SECTION_NAMES = {
    "1": "Disposiciones generales",
    "2A": "Nombramientos",
    "2B": "Oposiciones y concursos",
    "3": "Otras disposiciones",
    "5A": "Contratación del Sector Público",
    "5B": "Otros anuncios oficiales",
    "5C": "Anuncios particulares",
}


class BoeError(RuntimeError):
    pass


def _as_list(value: Any) -> list[Any]:
    """The API returns a bare object where there is one child and a list where
    there are several. Normalising here keeps the walk readable."""
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


@dataclass
class BoeSource:
    name: str = "boe"
    language: str = "spa"
    sections: tuple[str, ...] = OBLIGATION_SECTIONS
    timeout_s: float = 60.0
    max_attempts: int = 4
    #: Guard against a wide window turning into hundreds of calls by accident.
    max_days: int = 60
    client: httpx.Client | None = None
    rate_limiter: RateLimiter | None = None

    def __post_init__(self) -> None:
        self._client = self.client or httpx.Client(
            timeout=self.timeout_s,
            follow_redirects=True,
            headers={"User-Agent": "regwatch/0.1 (regulatory monitoring; contact via repo)"},
        )
        self._limiter = self.rate_limiter or RateLimiter(min_interval_s=1.0)

    # ---------------------------------------------------------------- discover

    def discover(self, since: date, until: date) -> Iterator[DocumentRef]:
        if since > until:
            raise ValueError(f"since ({since}) is after until ({until})")

        span = (until - since).days + 1
        if span > self.max_days:
            raise ValueError(
                f"window of {span} days exceeds max_days={self.max_days}; "
                "BOE discovery costs one request per day, so widen it deliberately"
            )

        day = since
        while day <= until:
            yield from self._discover_day(day)
            day += timedelta(days=1)

    def _discover_day(self, day: date) -> Iterator[DocumentRef]:
        url = SUMMARY_URL.format(yyyymmdd=day.strftime("%Y%m%d"))
        try:
            response = self._request("GET", url, headers={"Accept": "application/json"})
        except BoeError as exc:
            # Weekends and holidays have no bulletin. That is a normal absence,
            # not a fault, and must not abort a multi-day crawl.
            logger.info("no bulletin for %s (%s)", day.isoformat(), exc)
            return

        try:
            payload = response.json()
        except ValueError as exc:
            raise BoeError(f"BOE summary for {day} was not JSON: {response.text[:200]}") from exc

        sumario = (payload.get("data") or {}).get("sumario") or {}
        for diario in _as_list(sumario.get("diario")):
            for seccion in _as_list(diario.get("seccion")):
                codigo = str(seccion.get("codigo", ""))
                if self.sections and codigo not in self.sections:
                    continue
                section_name = SECTION_NAMES.get(codigo, seccion.get("nombre", ""))

                for departamento in _as_list(seccion.get("departamento")):
                    dept = departamento.get("nombre", "")
                    for epigrafe in _as_list(departamento.get("epigrafe")):
                        for item in _as_list(epigrafe.get("item")):
                            ref = self._to_ref(item, day, codigo, section_name, dept)
                            if ref is not None:
                                yield ref
                    # Some departments carry items directly, with no epígrafe.
                    for item in _as_list(departamento.get("item")):
                        ref = self._to_ref(item, day, codigo, section_name, dept)
                        if ref is not None:
                            yield ref

    def _to_ref(
        self, item: dict[str, Any], day: date, codigo: str, section: str, dept: str
    ) -> DocumentRef | None:
        doc_id = item.get("identificador")
        title = item.get("titulo")
        url_xml = item.get("url_xml")
        if not (doc_id and title and url_xml):
            logger.warning("skipping BOE item without id, title or xml url: %r", item)
            return None

        return DocumentRef(
            source=self.name,
            doc_id=str(doc_id),
            title=str(title),
            published=day,
            language=self.language,
            url=str(url_xml),
            meta={
                "section": codigo,
                "section_name": section,
                "department": dept,
                "attribution": ATTRIBUTION,
                "boe_url": item.get("url_html")
                or f"https://www.boe.es/diario_boe/txt.php?id={doc_id}",
            },
        )

    # ------------------------------------------------------------------- fetch

    def fetch(self, ref: DocumentRef, *, etag: str | None = None) -> FetchedDocument | None:
        """Fetch the structured XML.

        `etag` is accepted so this matches the Source protocol, and ignored:
        BOE sends neither ETag nor Last-Modified, so there is nothing to make
        the request conditional on. Pretending otherwise would make a crawl
        look cheaper than it is.
        """
        response = self._request("GET", ref.url, headers={"Accept": "application/xml"})
        return FetchedDocument(
            ref=ref,
            content=response.content,
            content_type=response.headers.get("content-type", "application/xml"),
        )

    # ---------------------------------------------------------------- plumbing

    def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        import time

        delays = backoff_delays(self.max_attempts)
        last: Exception | None = None

        for attempt, delay in enumerate(delays, start=1):
            self._limiter.wait()
            try:
                response = self._client.request(method, url, **kwargs)
            except httpx.HTTPError as exc:
                last = exc
                logger.warning("%s %s attempt %d failed: %s", method, url, attempt, exc)
            else:
                if response.status_code < 400:
                    return response
                if response.status_code == 404:
                    # A day with no bulletin, or a withdrawn document. Retrying
                    # will not conjure one.
                    raise BoeError(f"404 from {url}")
                if response.status_code == 429 or response.status_code >= 500:
                    last = BoeError(f"{response.status_code} from {url}")
                    logger.warning(
                        "%s %s attempt %d got %d, retrying",
                        method,
                        url,
                        attempt,
                        response.status_code,
                    )
                else:
                    raise BoeError(f"{response.status_code} from {url}: {response.text[:200]}")

            if attempt < len(delays):
                time.sleep(delay)

        raise BoeError(f"{method} {url} failed after {self.max_attempts} attempts") from last

    def close(self) -> None:
        if self.client is None:
            self._client.close()

    def __enter__(self) -> BoeSource:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
