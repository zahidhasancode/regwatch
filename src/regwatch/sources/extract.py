"""Turn fetched XHTML into plain text and article-sized chunks.

Stdlib only — `html.parser` handles a 1.3 MB EUR-Lex document in well under a
second, and avoiding lxml keeps the Lambda package small.

Chunking is structure-aware rather than fixed-size: legal text is already
divided into articles, and an article is the unit a brief cites. Splitting
mid-article would produce chunks that cite nothing useful.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser

# Tags whose content is never body text.
_SKIP = {"script", "style", "head", "meta", "link", "noscript"}
# Tags that imply a line break when they close.
_BLOCK = {
    "p",
    "div",
    "br",
    "li",
    "tr",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "table",
    "section",
    "article",
    "td",
    "th",
}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIP:
            self._skip_depth += 1
        elif tag == "br":
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag in _BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data.strip():
            self.parts.append(data)


def to_text(html: str | bytes, *, encoding: str = "utf-8") -> str:
    """Plain text from XHTML, with whitespace normalised but line structure kept."""
    if isinstance(html, bytes):
        html = html.decode(encoding, errors="replace")
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()

    text = "".join(parser.parts)
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# Article headings, across the conventions the sources actually use:
#
#   EUR-Lex   "Article 5"                        — alone on its line
#   BOE       "Artículo 5.\u2003Objeto."          — number, period, em-space, title
#
# The separator matters. Requiring end-of-line after the number missed every
# BOE heading; allowing any trailing text would promote body lines like
# "Article 5 of Regulation (EC) No 1907/2006 shall be amended" into headings.
# So after the number there must be either the end of the line, or a period or
# colon, or an em-space or tab — never a plain space followed by prose.
ARTICLE_RE = re.compile(
    r"^[ \t]*(?:Article|Artículo|Articolo|Artikel)\s+(\d+[a-z]?)"
    r"(?:[ \t]*[.:]?[ \t]*|[.:]?[\u2003\t][^\n]{0,90})[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass
class Chunk:
    """One article, or one span of text before the first article."""

    doc_id: str
    index: int
    heading: str
    text: str
    meta: dict[str, object] = field(default_factory=dict)

    @property
    def tokens_estimate(self) -> int:
        """Rough token count — 4 characters per token. Good enough for budgeting,
        not for billing; billing uses the provider's reported usage."""
        return max(1, len(self.text) // 4)


def chunk_by_article(
    text: str, *, doc_id: str, max_chars: int = 6000, overlap_chars: int = 200
) -> list[Chunk]:
    """Split on article boundaries, then split any over-long article on
    paragraphs with a small overlap so a sentence spanning the seam survives.

    The heading is kept on every chunk. A chunk reading "the fee is EUR 75"
    with no heading is useless to both the retriever and the reader.
    """
    if not text.strip():
        return []

    matches = list(ARTICLE_RE.finditer(text))
    sections: list[tuple[str, str]] = []

    if not matches:
        sections.append(("", text))
    else:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.append(("Preamble", preamble))
        for i, m in enumerate(matches):
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            heading = m.group(0).strip()
            body = text[start:end].strip()
            if body:
                sections.append((heading, body))

    chunks: list[Chunk] = []
    for heading, body in sections:
        for piece in _split_long(body, max_chars=max_chars, overlap_chars=overlap_chars):
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    index=len(chunks),
                    heading=heading,
                    text=f"{heading}\n{piece}".strip() if heading else piece,
                )
            )
    return chunks


def _split_long(body: str, *, max_chars: int, overlap_chars: int) -> list[str]:
    if len(body) <= max_chars:
        return [body]

    pieces: list[str] = []
    paragraphs = body.split("\n")
    current = ""

    for para in paragraphs:
        candidate = f"{current}\n{para}" if current else para
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            pieces.append(current)
            tail = current[-overlap_chars:] if overlap_chars else ""
            current = f"{tail}\n{para}" if tail else para
        else:
            # A single paragraph longer than the limit: hard-split it.
            for i in range(0, len(para), max_chars):
                pieces.append(para[i : i + max_chars])
            current = ""

    if current:
        pieces.append(current)
    return pieces
