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


#: BOE XML marks every real heading — "Artículo 3.", "Artículo único.",
#: "Disposición final primera.", "Primero." in a resolution, "Primera." in an
#: agreement — as <p class="articulo">, and each annex as <p class="anexo_num">
#: ("ANEXO I") or <p class="anexo"> ("ANEXO"). Measured on 431 BOE documents
#: (2026-12-05): 343 mark at least one; the regex found headings in 76. It found
#: none of the disposiciones or ordinal headings, promoted table cells such as
#: "Artículo 192." (a cross-reference to another law) into headings, and filed
#: every annex under the last article before it.
_BOE_HEADING_TAG = re.compile(r'(<p\s+class="(?:articulo|anexo_num|anexo)"[^>]*>)(\s*)')
#: Put in front of each marked heading before the text is extracted, and taken
#: out again after. A private-use character: no published text contains one.
_MARK = "\ue000"


def is_boe_xml(content: str | bytes) -> bool:
    if isinstance(content, bytes):
        content = content[:400].decode("utf-8", errors="replace")
    return "<documento" in content[:400]


def boe_text(content: str | bytes) -> tuple[str, list[tuple[int, int, str]]]:
    """Text of a BOE XML document, and where each heading the publisher marked
    starts and ends in it.

    The heading paragraphs are tagged before the text is extracted, so each one
    is found where the publisher put it. Searching the text for the heading's
    words finds the wrong place: a BOE law's index lists every article heading,
    word for word, before the articles start. A document that marks no headings
    gets none — guessing them from the text is what produced the false ones.

    The text is the same as `to_text(content)`; only the positions are added.
    """
    if isinstance(content, bytes):
        content = content.decode("utf-8", errors="replace")
    marked = to_text(_BOE_HEADING_TAG.sub(lambda m: m.group(1) + m.group(2) + _MARK, content))
    lines: list[str] = []
    spans: list[tuple[int, int, str]] = []
    pos = 0
    for line in marked.split("\n"):
        if _MARK in line:
            heading = line.startswith(_MARK)
            line = line.replace(_MARK, "").strip(" ")
            if heading and line:
                spans.append((pos, pos + len(line), line))
        if not line and lines and not lines[-1]:
            continue  # an emptied line: collapse blank runs as to_text does
        lines.append(line)
        pos += len(line) + 1
    text = "\n".join(lines)
    lead = len(text) - len(text.lstrip())
    text = text.strip()
    return text, [(a - lead, b - lead, h) for a, b, h in spans]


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
    text: str,
    *,
    doc_id: str,
    max_chars: int = 6000,
    overlap_chars: int = 200,
    spans: list[tuple[int, int, str]] | None = None,
) -> list[Chunk]:
    """Split on article boundaries, then split any over-long article on
    paragraphs with a small overlap so a sentence spanning the seam survives.

    `spans`, from `boe_text`, are the publisher's own headings; when given
    (even empty) they replace the heading pattern. See `chunk_document`.

    The heading is kept on every chunk. A chunk reading "the fee is EUR 75"
    with no heading is useless to both the retriever and the reader.
    """
    if not text.strip():
        return []

    if spans is None:
        spans = [(m.start(), m.end(), m.group(0).strip()) for m in ARTICLE_RE.finditer(text)]
    sections: list[tuple[str, str]] = []

    if not spans:
        sections.append(("", text))
    else:
        preamble = text[: spans[0][0]].strip()
        if preamble:
            sections.append(("Preamble", preamble))
        for i, (_, start, heading) in enumerate(spans):
            end = spans[i + 1][0] if i + 1 < len(spans) else len(text)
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


def chunk_document(
    content: str | bytes, *, doc_id: str, max_chars: int = 6000, overlap_chars: int = 200
) -> tuple[str, list[Chunk]]:
    """Text and chunks from stored content, using the publisher's headings
    where it marks them. Every caller that chunks a stored document goes
    through here, so the corpus, the labeller and the crawler agree.

    A PDF gives no text: nothing here can read one, and its bytes decoded as
    XHTML would be indexed as if they were law."""
    if isinstance(content, bytes) and content.startswith(b"%PDF"):
        return "", []
    if is_boe_xml(content):
        text, spans = boe_text(content)
    else:
        text, spans = to_text(content), None
    chunks = chunk_by_article(
        text, doc_id=doc_id, max_chars=max_chars, overlap_chars=overlap_chars, spans=spans
    )
    return text, chunks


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
