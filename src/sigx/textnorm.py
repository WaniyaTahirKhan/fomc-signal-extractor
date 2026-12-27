"""Deterministic text, number and date normalisation shared by retrieval and verification."""
from __future__ import annotations

import re

MONTHS = ["january", "february", "march", "april", "may", "june", "july",
          "august", "september", "october", "november", "december"]
_M = "|".join(MONTHS)
FULL_DATE = re.compile(rf"\b({_M})\s+(\d{{1,2}})(?:\s*[-–]\s*\d{{1,2}})?(?:,\s*(\d{{4}}))?\b", re.I)
MONTH_YEAR = re.compile(rf"\b({_M})(?:\s+\d{{1,2}}(?:\s*[-–]\s*\d{{1,2}})?,)?\s+(\d{{4}})\b", re.I)
ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
NUMBER = re.compile(r"(?<![\w.])(?:(\d+)[- ](\d+)/(\d+)|(\d+)/(\d+)|(\d[\d,]*(?:\.\d+)?|\.\d+))(?![\d/])")

_CHARS = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-",
                        "\u2011": "-", "\u2010": "-", "\u00a0": " "})


VULGAR = {"½": "1/2", "¼": "1/4", "¾": "3/4"}


def normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Lower-case, unify punctuation, collapse whitespace; keep a map back to original offsets."""
    out, idx = [], []
    for i, ch in enumerate(text.translate(_CHARS)):
        if ch.isspace():
            if out and out[-1] != " ":
                out.append(" ")
                idx.append(i)
        else:
            low = ch.lower()
            out.append(low if len(low) == 1 else ch)
            idx.append(i)
    return "".join(out), idx


def normalize(text: str) -> str:
    return normalize_with_map(text)[0].strip()


def numbers_in(text: str) -> set[float]:
    """All numeric values in `text`. '4-1/4' is 4.25. Calendar dates and years are not values."""
    t = text.translate(_CHARS)
    for ch, frac in VULGAR.items():  # "4½" and "4-½" both mean 4-1/2
        t = re.sub(rf"(?<=\d)[- ]?{ch}", "-" + frac, t).replace(ch, frac)
    for rx in (ISO_DATE, FULL_DATE, MONTH_YEAR, YEAR):
        t = rx.sub(" ", t)
    vals = set()
    for m in NUMBER.finditer(t):
        whole, n1, d1, n2, d2, dec = m.groups()
        if whole and int(d1):
            vals.add(int(whole) + int(n1) / int(d1))
        elif n2 and int(d2):
            vals.add(int(n2) / int(d2))
        elif dec:
            vals.add(float(dec.replace(",", "")))
    return vals


def has_number(value: float, pool: set[float]) -> bool:
    return any(abs(value - p) < 1e-6 for p in pool)


def question_months(question: str) -> set[str]:
    """Meeting months named in a question, as 'YYYY-MM'."""
    out = {f"{y}-{MONTHS.index(m.lower()) + 1:02d}" for m, y in MONTH_YEAR.findall(question)}
    return out | {f"{y}-{m}" for y, m, _ in ISO_DATE.findall(question)}
