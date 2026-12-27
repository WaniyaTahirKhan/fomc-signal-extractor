"""Deterministic grounding checks. No model is involved, so the same input always gives the same verdict.

What this proves: every quote is verbatim, every number and name appears in a verified quote, and the
quote comes from the meeting that was asked about. For the attributes listed in ATTRIBUTES it also checks
that the quote names the attribute in the question. What it cannot prove: that an attribute outside that
list is the right one, or that a quote naming two attributes had the right value taken from it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .extract import Extraction
from .retrieval import Hit
from .textnorm import has_number, normalize, normalize_with_map, numbers_in, question_months

MIN_QUOTE = 20
ACTION_WORDS = {
    "raise": r"\b(?:decided|voted|agreed)\b[^.]*?\bto (?:raise|increase)\b",
    "lower": r"\b(?:decided|voted|agreed)\b[^.]*?\bto (?:lower|reduce|decrease)\b",
    "maintain": r"\b(?:decided|voted|agreed)\b[^.]*?\bto (?:maintain|keep|leave)\b",
}

# If the question names one of these, the evidence has to name it too.
ATTRIBUTES = [r"reserve balances", r"reverse repurchase", r"primary credit", r"target range", r"unemployment rate",
              r"\bcore\b", r"\bcpi\b|consumer price index", r"\bpce\b|personal consumption expenditures",
              r"trimmed mean", r"\bcaps?\b"]


@dataclass
class Citation:
    doc_id: str
    date: str
    chunk_id: str
    start: int
    end: int
    quote: str


@dataclass
class Verdict:
    accepted: bool
    reasons: list[str] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)


def locate(quote: str, hit: Hit) -> Citation | None:
    """Find a quote in a chunk and return the exact original text with document offsets."""
    q = normalize(quote).strip("\"' ")
    if len(q) < MIN_QUOTE:
        return None
    hay, idx = normalize_with_map(hit.chunk.text)
    at = hay.find(q)
    if at < 0:
        return None
    a, b = idx[at], idx[at + len(q) - 1] + 1
    c = hit.chunk
    return Citation(c.doc_id, c.date, c.chunk_id, c.start + a, c.start + b, c.text[a:b])


def verify(question: str, ex: Extraction | None, hits: list[Hit]) -> Verdict:
    if ex is None:
        return Verdict(False, ["schema_invalid"])
    if not ex.answerable:
        return Verdict(False, ["model_abstained"])
    if not (ex.numbers or ex.names or ex.action != "not_applicable"):
        return Verdict(False, ["empty_signal"])

    reasons, cites = [], []
    for ev in ex.evidence:
        order = sorted(range(len(hits)), key=lambda i: i != ev.source - 1)  # cited source first
        found = next((c for i in order if (c := locate(ev.quote, hits[i]))), None)
        if found:
            cites.append(found)
        else:
            reasons.append("quote_not_in_source")
    if not cites:
        return Verdict(False, reasons or ["no_evidence"])

    months = question_months(question)
    if months and any(c.date[:7] not in months for c in cites):
        reasons.append("wrong_meeting")

    support = " \n ".join(c.quote for c in cites)
    q_norm, s_norm = normalize(question), normalize(support)
    if any(re.search(a, q_norm) and not re.search(a, s_norm) for a in ATTRIBUTES):
        reasons.append("wrong_attribute")
    pool = numbers_in(support)
    if any(not has_number(n, pool) for n in ex.numbers):
        reasons.append("number_not_in_quote")
    if any(not has_number(n, pool) for n in numbers_in(ex.answer)):
        reasons.append("answer_number_not_in_quote")
    words = set(re.findall(r"[a-z']+", normalize(support)))
    for name in ex.names:
        parts = re.findall(r"[a-z']+", normalize(name))
        if not parts or parts[-1] not in words:
            reasons.append("name_not_in_quote")
    if ex.action != "not_applicable" and not re.search(ACTION_WORDS[ex.action], normalize(support)):
        reasons.append("action_not_in_quote")
    return Verdict(not reasons, sorted(set(reasons)), cites)
