"""EUR-Lex source, via the Publications Office CELLAR service.

Two endpoints, both verified against the live service on 2026-11-29:

* **Discovery** — SPARQL over the CDM ontology at
  `https://publications.europa.eu/webapi/rdf/sparql`, POST, with
  `Accept: application/sparql-results+json`. A date-windowed query took ~5s.

* **Content** — content negotiation on the CELEX id at
  `http://publications.europa.eu/resource/celex/{CELEX}`.

Things that cost an hour to discover, recorded so they do not cost it twice:

* `application/xhtml+xml` and `application/pdf` return 200. **`text/html`,
  `text/plain` and `application/xml` all return 404** with "does not hold a
  content datastream of the requested type" — the format has to be one the
  document actually has, and XHTML is the one to use for text.
* `Accept-Language` takes a **three-letter** code (`eng`, `spa`), not `en`.
* `cdm:work_date_document` on a *consolidated* text is the date the
  consolidation applies from, which is often in the future. A naive date query
  returns documents dated 2028 and 2029. Consolidated CELEX ids begin with `0`,
  so new legislation is filtered with `^3[0-9]{4}[RLD][0-9]+$` — sector 3,
  year, then Regulation, directive (L) or Decision.

No API key is required. Reuse of EUR-Lex content is permitted under Commission
Decision 2011/833/EU, with attribution; the attribution line is carried in each
document's metadata.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from typing import Any

import httpx

from .base import (
    DocumentRef,
    FetchedDocument,
    RateLimiter,
    backoff_delays,
)

logger = logging.getLogger(__name__)

SPARQL_ENDPOINT = "https://publications.europa.eu/webapi/rdf/sparql"
CELEX_BASE = "http://publications.europa.eu/resource/celex"

ATTRIBUTION = (
    "Source: EUR-Lex, © European Union, 1998-2026. Reused under Commission Decision 2011/833/EU."
)

# ISO 639-3, which is what the service expects.
LANGUAGE_URI = "http://publications.europa.eu/resource/authority/language/{code}"

# Only formats the service actually serves. Ordered by preference for text.
CONTENT_TYPES = {
    "xhtml": "application/xhtml+xml",
    "pdf": "application/pdf",
}

DISCOVERY_QUERY = """
PREFIX cdm: <http://publications.europa.eu/ontology/cdm#>
SELECT ?celex ?date ?title WHERE {{
  ?work cdm:resource_legal_id_celex ?celex ;
        cdm:work_date_document ?date .
  ?exp cdm:expression_belongs_to_work ?work ;
       cdm:expression_uses_language <{language_uri}> ;
       cdm:expression_title ?title .
  FILTER(REGEX(STR(?celex), "{celex_pattern}"))
  FILTER(?date >= "{since}"^^<http://www.w3.org/2001/XMLSchema#date>)
  FILTER(?date <= "{until}"^^<http://www.w3.org/2001/XMLSchema#date>)
}}
ORDER BY DESC(?date)
LIMIT {limit}
"""

# Sector 3 (legislation), four-digit year, then R/L/D. Excludes consolidated
# texts, which start with 0 and carry future dates.
NEW_LEGISLATION = "^3[0-9]{4}[RLD][0-9]+$"


class EurLexError(RuntimeError):
    pass


@dataclass
class EurLexSource:
    """Discovery and fetching for EUR-Lex.

    `client` is injectable so the whole source can be tested offline against
    recorded responses — no network in CI.
    """

    name: str = "eur-lex"
    language: str = "eng"
    celex_pattern: str = NEW_LEGISLATION
    limit: int = 200
    timeout_s: float = 90.0
    max_attempts: int = 4
    client: httpx.Client | None = None
    rate_limiter: RateLimiter | None = None

    def __post_init__(self) -> None:
        self._client = self.client or httpx.Client(
            timeout=self.timeout_s,
            follow_redirects=True,
            headers={"User-Agent": "regwatch/0.1 (regulatory monitoring; contact via repo)"},
        )
        self._limiter = self.rate_limiter or RateLimiter(min_interval_s=1.0)

    # ---------------------------------------------------------------- discovery

    def discover(self, since: date, until: date) -> Iterator[DocumentRef]:
        if since > until:
            raise ValueError(f"since ({since}) is after until ({until})")

        query = DISCOVERY_QUERY.format(
            language_uri=LANGUAGE_URI.format(code=self.language.upper()),
            celex_pattern=self.celex_pattern,
            since=since.isoformat(),
            until=until.isoformat(),
            limit=self.limit,
        )
        payload = self._sparql(query)

        for row in payload.get("results", {}).get("bindings", []):
            try:
                celex = row["celex"]["value"]
                published = date.fromisoformat(row["date"]["value"][:10])
                title = row["title"]["value"]
            except (KeyError, ValueError) as exc:
                logger.warning("skipping malformed SPARQL row: %s", exc)
                continue

            yield DocumentRef(
                source=self.name,
                doc_id=celex,
                title=title,
                published=published,
                language=self.language,
                url=f"{CELEX_BASE}/{celex}",
                meta={
                    "celex": celex,
                    "attribution": ATTRIBUTION,
                    "eurlex_url": f"https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:{celex}",
                },
            )

    def _sparql(self, query: str) -> dict[str, Any]:
        response = self._request(
            "POST",
            SPARQL_ENDPOINT,
            headers={"Accept": "application/sparql-results+json"},
            data={"query": query},
        )
        try:
            return response.json()
        except ValueError as exc:
            raise EurLexError(
                f"SPARQL endpoint returned non-JSON ({response.status_code}): {response.text[:200]}"
            ) from exc

    # ------------------------------------------------------------------- fetch

    def fetch(
        self,
        ref: DocumentRef,
        *,
        fmt: str = "xhtml",
        etag: str | None = None,
    ) -> FetchedDocument | None:
        """Fetch a document, or return None if it has not changed.

        Passing the stored `etag` makes this a conditional request. CELLAR
        honours `If-None-Match` and answers 304 with an empty body, which turns
        a re-crawl of unchanged documents from megabytes into nothing. Measured
        on 32026R2593: 79,696 bytes unconditionally, 0 bytes with a current
        ETag, and a full 200 again once the ETag is stale.
        """
        if fmt not in CONTENT_TYPES:
            raise ValueError(f"fmt must be one of {sorted(CONTENT_TYPES)}, got {fmt!r}")
        accept = CONTENT_TYPES[fmt]

        headers = {"Accept": accept, "Accept-Language": self.language}
        if etag:
            headers["If-None-Match"] = etag

        response = self._request("GET", f"{CELEX_BASE}/{ref.doc_id}", headers=headers)

        if response.status_code == 304:
            return None

        return FetchedDocument(
            ref=ref,
            content=response.content,
            content_type=response.headers.get("content-type", accept),
            etag=response.headers.get("etag"),
            last_modified=response.headers.get("last-modified"),
        )

    # ----------------------------------------------------------------- plumbing

    def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        """Retry on 429 and 5xx with jittered backoff. A 404 is not retried:
        for CELLAR it means the format does not exist for that document, and
        retrying will never change that."""
        delays = backoff_delays(self.max_attempts)
        last_error: Exception | None = None

        for attempt, delay in enumerate(delays, start=1):
            self._limiter.wait()
            try:
                response = self._client.request(method, url, **kwargs)
            except httpx.HTTPError as exc:
                last_error = exc
                logger.warning("%s %s attempt %d failed: %s", method, url, attempt, exc)
            else:
                if response.status_code < 400:
                    return response
                if response.status_code in (429,) or response.status_code >= 500:
                    last_error = EurLexError(
                        f"{response.status_code} from {url}: {response.text[:200]}"
                    )
                    logger.warning(
                        "%s %s attempt %d got %d, retrying",
                        method,
                        url,
                        attempt,
                        response.status_code,
                    )
                else:
                    raise EurLexError(f"{response.status_code} from {url}: {response.text[:200]}")

            if attempt < len(delays):
                time.sleep(delay)

        raise EurLexError(
            f"{method} {url} failed after {self.max_attempts} attempts"
        ) from last_error

    def close(self) -> None:
        if self.client is None:
            self._client.close()

    def __enter__(self) -> EurLexSource:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
