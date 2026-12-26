"""Figures in a brief, checked against the source text.

The citation check proves a brief cites a retrieved document and no article the
source lacks. It said nothing about numbers, and the first real-model run showed
why that matters: asked about a catalogue listing 27 occupations, the model
wrote "29"; after a prompt rule against counting, "24". A rule the model can
ignore is not a check, so this one compares digits.

Spanish legal text often spells numbers out ("en el plazo de quince días"), and
a brief written in English rightly turns that into "15 days". So a number the
source spells out counts as that figure. Compound forms ("treinta y un") are
not read; a brief that needs one goes through repair like any other failure.
"""

from __future__ import annotations

import re

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_BRACKETED = re.compile(r"\[[^\]]*\]")
_WORD = re.compile(r"[^\W\d_]+")

_SPELLED: dict[str, str] = {
    word: str(value)
    for value, words in {
        1: "un uno una primer primero primera one first",
        2: "dos segundo segunda two second",
        3: "tres tercer tercero tercera three third",
        4: "cuatro cuarto cuarta four fourth",
        5: "cinco quinto quinta five fifth",
        6: "seis sexto sexta six sixth",
        7: "siete séptimo séptima seven seventh",
        8: "ocho octavo octava eight eighth",
        9: "nueve noveno novena nine ninth",
        10: "diez décimo décima ten tenth",
        11: "once eleven",
        12: "doce twelve",
        13: "trece thirteen",
        14: "catorce fourteen",
        15: "quince fifteen",
        16: "dieciséis sixteen",
        17: "diecisiete seventeen",
        18: "dieciocho eighteen",
        19: "diecinueve nineteen",
        20: "veinte twenty",
        21: "veintiún veintiuno veintiuna",
        22: "veintidós",
        23: "veintitrés",
        24: "veinticuatro",
        25: "veinticinco",
        26: "veintiséis",
        27: "veintisiete",
        28: "veintiocho",
        29: "veintinueve",
        30: "treinta thirty",
        40: "cuarenta forty",
        50: "cincuenta fifty",
        60: "sesenta sixty",
        70: "setenta seventy",
        80: "ochenta eighty",
        90: "noventa ninety",
        100: "cien ciento hundred",
        1000: "mil thousand",
    }.items()
    for word in words.split()
}


def figures(text: str) -> set[str]:
    """Every figure written in digits, as its digits alone, so "8.280,23" and
    "8,280.23" are one figure and "05" is "5"."""
    return {re.sub(r"[.,]", "", n).lstrip("0") or "0" for n in _NUMBER.findall(text)}


def spelled(text: str) -> set[str]:
    """Every number `text` spells out, as digits."""
    return {_SPELLED[w] for w in _WORD.findall(text.lower()) if w in _SPELLED}


# "Articles 5.1, 23.1 and 246": the word, then the numbers that follow it.
_ARTICLES = re.compile(
    r"\b(?:articles?|art[íi]culos?|arts?\.)\s+\d+(?:\.\d+)*(?:\s*(?:,|and|or|y|o)\s*\d+(?:\.\d+)*)*",
    re.IGNORECASE,
)
_SECTION = re.compile(r"(?<![\d.])(\d+)\.(\d+)(?![\d.]*\d)")
# "1", "1 y 2", "primero". The separators need a comma or spaces, so a long word
# can only be read one way and hostile text cannot make the match slow.
_NUMBERS = r"((?:\w+(?:\s*,\s*|\s+(?:and|or|y|o)\s+))*\w+)"
_SECTION_FIRST = re.compile(
    rf"\b(?:apartados?|párrafos?|paragraphs?)\s+{_NUMBERS}\s+(?:del|of)\s+(?:art[íi]culo|article)\s+(\d+)",
    re.IGNORECASE,
)
_ARTICLE_FIRST = re.compile(
    rf"\b(?:art[íi]culo|article)\s+(\d+)\s*,?\s*(?:apartados?|párrafos?|paragraphs?)\s+{_NUMBERS}",
    re.IGNORECASE,
)


def article_sections(source: str) -> set[str]:
    """Every article section the source names, as "5.1", however it writes it:
    "artículo 5.1", "Article 5(1)", "apartado 1 del artículo 5" or
    "artículo 5, apartado 1"."""
    named = {f"{a}.{b}" for a, b in _SECTION.findall(source)}
    named |= {f"{a}.{b}" for a, b in re.findall(r"(?<!\d)(\d+)\((\d+)\)", source)}
    pairs = [(a, b) for b, a in _SECTION_FIRST.findall(source)] + _ARTICLE_FIRST.findall(source)
    for article, sections in pairs:
        named |= {f"{article}.{n}" for n in figures(sections) | spelled(sections)}
    return named


def ungrounded_figures(brief: str, source: str) -> list[str]:
    """Figures in the brief that the source gives neither in digits nor in
    words. Citations in square brackets are not figures; they are checked on
    their own.

    Nor is "article 5.1" the figure 51. It names section 1 of article 5, which
    Spanish law often writes "apartado 1 del artículo 5", so it is checked as
    that. The count "51 occupations" is still a figure, and still caught.
    """
    text = _BRACKETED.sub(" ", brief)
    cited: set[str] = set()

    def take(match: re.Match[str]) -> str:
        cited.update(f"{a}.{b}" for a, b in _SECTION.findall(match.group()))
        return _SECTION.sub(" ", match.group())

    claimed = figures(_ARTICLES.sub(take, text)) - figures(source) - spelled(source)
    return sorted(claimed | (cited - article_sections(source)), key=lambda f: (len(f), f))
