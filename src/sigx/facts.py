"""One row of cited facts per FOMC meeting, read from the statement and implementation note.

These documents follow fixed wording, so plain patterns are more reliable than a model here. The build
fails if a statement and its separately published note disagree, or if the verb and the numbers do.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from .ingest import Doc, load_docs
from .textnorm import numbers_in
from .verify import Citation

NAME = r"[A-Z][a-z]+(?: [A-Z]\.)? [A-Z][a-z]+"
VERBS = {"raise": "raise", "lower": "lower", "maintain": "maintain", "keep": "maintain"}


@dataclass
class Dissent:
    name: str  # surname
    stance: str  # easier | tighter | other, relative to what the Committee did
    preferred_change: float | None  # percentage points; None if the rate was not the objection


@dataclass
class Meeting:
    date: str
    low: float
    high: float
    action: str
    change: float
    dissents: list[Dissent]
    reserve_rate: float | None
    reverse_repo_rate: float | None
    primary_credit_rate: float | None
    cites: dict[str, Citation] = field(default_factory=dict)


def cite(doc: Doc, m: re.Match) -> Citation:
    return Citation(doc.doc_id, doc.date, doc.doc_id, m.start(), m.end(), m.group(0))


def parse_dissents(text: str, change: float) -> list[Dissent]:
    """'A and B, who preferred X; and C, who preferred Y' becomes three rows."""
    body = re.sub(r"^Voting against .*? (?:was|were) ", "", text)
    parts = re.split(r",? who ", body)
    out, names = [], parts[0]
    for i, part in enumerate(parts[1:], 1):
        pref, nxt = part, ""
        if i < len(parts) - 1:
            pref, nxt = re.split(r"[;,] and ", part, maxsplit=1)
        step = re.search(r"to (raise|lower) .*? by ([\d./]+) percentage point", pref)
        if step:
            size = max(numbers_in(step.group(2)))
            want = size if step.group(1) == "raise" else -size
        elif re.search(r"preferred (?:no change|to maintain)", pref):
            want = 0.0
        else:
            want = None
        stance = "other" if want is None or want == change else "tighter" if want > change else "easier"
        out += [Dissent(n.split()[-1], stance, want) for n in re.findall(NAME, names)]
        names = nxt
    return out


def build(docs: list[Doc]) -> list[Meeting]:
    by_id = {d.doc_id: d for d in docs}
    rows: list[Meeting] = []
    for s in sorted((d for d in docs if d.kind == "statement"), key=lambda d: d.date):
        dec = re.search(r"[^\n.]*[Tt]he Committee decided to (raise|lower|maintain|keep) the target range for the federal "
                        r"funds rate[^\n]*?(?:to|at) ([\d/-]+ to [\d/-]+) percent\b", s.text)
        if not dec:
            continue  # a release without a rate decision
        low, high = sorted(numbers_in(dec.group(2)))
        action = VERBS[dec.group(1)]
        change = round(high - rows[-1].high, 4) if rows else 0.0
        if {"raise": 1, "lower": -1, "maintain": 0}[action] != (change > 0) - (change < 0):
            raise ValueError(f"{s.doc_id}: the verb '{action}' does not match a change of {change}")
        cites = {"decision": cite(s, dec)}
        against = re.search(r"Voting against [^\n]*", s.text)
        dissents = []
        if against:
            end = re.search(r"(?:percent|meeting|holdings|time)\.", against.group(0))
            against = re.compile(re.escape(against.group(0)[:end.end()] if end else against.group(0))).search(s.text)
            cites["dissents"] = cite(s, against)
            dissents = parse_dissents(against.group(0), change)
        rates = dict.fromkeys(("reserve_rate", "reverse_repo_rate", "primary_credit_rate"))
        note = by_id.get(s.doc_id.replace("statement", "implementation_note"))
        if note:
            rng = re.search(r"target range of ([^\n]*?percent)", note.text)
            if rng and sorted(numbers_in(rng.group(1))) != [low, high]:
                raise ValueError(f"{s.doc_id}: the statement and implementation note give different ranges")
            for key, pat in (("reserve_rate", r"interest rate paid on reserve balances (?:to|at) ([\d.]+) percent"),
                             ("reverse_repo_rate", r"reverse repurchase agreement operations[^\n]*?offering rate of ([\d.]+) percent"),
                             ("primary_credit_rate", r"primary credit rate[^.]*?(?:to|at)[^.\d]*([\d./-]+) percent")):
                m = re.search(pat, note.text)
                if m:
                    rates[key] = max(numbers_in(m.group(1)))
                    cites[key] = cite(note, m)
        rows.append(Meeting(s.date, low, high, action, change, dissents, cites=cites, **rates))
    return rows


@lru_cache
def meetings() -> list[Meeting]:
    return build(load_docs())
