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


def ungrounded_figures(brief: str, source: str) -> list[str]:
    """Figures in the brief that the source gives neither in digits nor in
    words. Citations in square brackets are not figures; they are checked on
    their own."""
    claimed = figures(_BRACKETED.sub(" ", brief))
    return sorted(claimed - figures(source) - spelled(source), key=lambda f: (len(f), f))
