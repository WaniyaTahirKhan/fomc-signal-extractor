"""Turn a question into a query plan, check the plan against the question, and run it without a model.

The model never counts, compares or does arithmetic. It only fills in the Plan.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from .facts import Meeting, meetings
from .textnorm import normalize, question_months
from .verify import Citation

Measure = Literal["date", "target_range", "action", "change", "dissenters", "dissent_votes", "reserve_rate",
                  "reverse_repo_rate", "primary_credit_rate", "preferred_change", "preferred_range", "none"]


class Plan(BaseModel):
    route: Literal["single", "table", "table_then_minutes", "compare_minutes", "unsupported"]
    months: list[str] = Field(description="Meeting months named in the question, YYYY-MM")
    start: str = Field(description="Earliest meeting month to consider, YYYY-MM, or empty")
    end: str = Field(description="Latest meeting month to consider, YYYY-MM, or empty")
    action: Literal["any", "raise", "lower", "maintain"]
    change_size: float = Field(description="Only meetings that moved by this many percentage points, or 0")
    range_high: float = Field(description="Only meetings whose range has this upper bound, or 0")
    range_above: float = Field(description="Only meetings whose range goes above this, or 0")
    dissent: Literal["any", "some", "easier", "tighter", "other", "split"]
    dissenter: str = Field(description="Surname, or empty")
    pick: Literal["all", "first", "last", "highest_range", "lowest_range", "most_dissents"]
    shift: int = Field(description="0, or 1 for the meeting right after the picked one, -1 for right before")
    measure: Measure
    minus: Measure = Field(description="Second measure to subtract at the same meeting, or none")
    combine: Literal["each", "count_meetings", "streak", "total", "difference", "names_any", "names_repeated",
                     "names_in_all", "names_only_in_last"]
    questions: list[str] = Field(description="Questions for the minutes; empty unless the route needs them")


PROMPT = """Write a query plan for a question about Federal Reserve (FOMC) meetings. Do not answer the question.

There is a table with one row per meeting, {first} to {last}. Columns: date, target_range, action (raise, lower,
maintain), change (percentage points), dissenters, dissent_votes, reserve_rate (interest on reserve balances),
reverse_repo_rate, primary_credit_rate, and for each dissenter preferred_change and preferred_range.
Economic data such as unemployment and inflation is NOT in the table. It is only in the minutes.

route:
- "table": the table alone can answer it.
- "table_then_minutes": the table finds one meeting, then the minutes of that meeting have the answer. Put one question
  in "questions" and write {{meeting}} where the month and year belong.
- "compare_minutes": the difference between two figures from the minutes. Put exactly two complete questions in
  "questions". Each names the month and year of its FOMC meeting.
- "single": one named meeting and a fact that is not in the table.
- "unsupported": anything else.

Filters (all must hold): months, start, end, action, change_size, range_high, range_above, dissent, dissenter.
Use "months" for specific named meetings, and "start" and "end" for periods. A year is YYYY-01 to YYYY-12. Leave out dates the
question does not give; never fill in dates from memory.
dissent: "some" = at least one; "easier" or "tighter" = someone wanted lower or higher rates than the decision; "other" =
the objection was not about the rate; "split" = some wanted easier and others tighter.
Then "pick" chooses among the matches, and "shift" moves to a neighboring meeting.
combine: "each" reports the measure; "count_meetings" counts matches; "streak" counts matching meetings in a row from
the first match; "total" adds the measure up; "difference" is last minus first; "names_any" lists everyone;
"names_repeated" those appearing at two or more meetings; "names_in_all" those at every meeting; "names_only_in_last"
those at the last meeting but not the earlier ones.

Examples:
"How many meetings in 2021 changed rates by 1/4 point?" -> route table, start 2021-01, end 2021-12, change_size 0.25, measure none, combine count_meetings
"What was the reserve balances rate at the meeting after the last 2024 cut?" -> route table, start 2024-01, end 2024-12, action lower, pick last, shift 1, measure reserve_rate, combine each

Defaults when unused: empty text or list, 0, "any", "all", "none", "each".

Question: {question}"""


@dataclass
class Outcome:
    accepted: bool
    reasons: list[str] = field(default_factory=list)
    numbers: list[float] = field(default_factory=list)
    names: list[str] = field(default_factory=list)
    dates: list[str] = field(default_factory=list)
    action: str = "not_applicable"
    meetings_used: list[str] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)


AGGREGATE = re.compile(r"how many (?!percent)|\bfirst\b|\blast\b|highest|lowest|\bmost\b|more than once|\bboth\b|\bafter\b|"
                       r"\bbefore\b|between|\btotal\b|consecutive|in a row|\bever\b|than (?:in|at|after)|\bhigher\b|\blower than\b", re.I)


def needs_plan(question: str) -> bool:
    """One named meeting and no comparison goes straight to the single-meeting pipeline."""
    return len(question_months(question)) != 1 or bool(AGGREGATE.search(question))


def check_plan(question: str, p: Plan) -> list[str]:
    """Deterministic checks that the plan kept the dates, people and direction in the question."""
    q, bad = normalize(question), []
    named = question_months(question)
    if p.route in ("table", "table_then_minutes"):
        lo, hi = p.start or "0000-00", p.end or "9999-99"
        in_plan = set(p.months)
        # a named month must be a filter or lie at or inside the window's edges
        if any(m not in in_plan and not ((p.start or p.end) and lo <= m <= hi) for m in named):
            bad.append("plan_dropped_a_date")
        if in_plan - named and named:
            bad.append("plan_invented_a_date")
        years = set(re.findall(r"\b20\d\d\b", q))
        if len(years) == 1 and not named and re.search(r"\b(?:in|of|during) (?:its )?(?:scheduled )?20\d\d\b", q):
            y = years.pop()
            if not (p.start[:4] == p.end[:4] == y or (in_plan and all(m.startswith(y) for m in in_plan))):
                bad.append("plan_ignored_the_year")
        up, down = re.search(r"\b(?:hikes?|raised?|raises)\b", q), re.search(r"\b(?:cuts?|lowered)\b", q)
        if (up and not down and p.action == "lower") or (down and not up and p.action == "raise"):
            bad.append("plan_reversed_the_action")
        words = set(re.findall(r"[a-z']+", q))
        people = {d.name.lower() for m in meetings() for d in m.dissents} | {"powell"}
        if any(n != p.dissenter.lower() for n in people & words):
            bad.append("plan_dropped_a_person")
    if p.route == "compare_minutes":
        if len(p.questions) != 2:
            bad.append("plan_needs_two_questions")
        asked = set().union(*(question_months(x) for x in p.questions)) if p.questions else set()
        if named - asked:
            bad.append("plan_dropped_a_date")
    if p.route == "table_then_minutes" and (len(p.questions) != 1 or "{meeting}" not in p.questions[0]):
        bad.append("plan_bad_follow_up")
    return bad


def select(p: Plan, rows: list[Meeting]) -> list[Meeting]:
    def ok(m: Meeting) -> bool:
        stances = {d.stance for d in m.dissents}
        return ((not p.months or m.date[:7] in p.months)
                and (not p.start or m.date[:7] >= p.start) and (not p.end or m.date[:7] <= p.end)
                and (p.action == "any" or m.action == p.action)
                and (not p.change_size or abs(abs(m.change) - abs(p.change_size)) < 1e-6)
                and (not p.range_high or abs(m.high - p.range_high) < 1e-6)
                and (not p.range_above or m.high > p.range_above)
                and (p.dissent == "any" or (p.dissent == "some" and stances) or p.dissent in stances
                     or (p.dissent == "split" and {"easier", "tighter"} <= stances))
                and (not p.dissenter or p.dissenter.lower() in {d.name.lower() for d in m.dissents}))

    found = [m for m in rows if ok(m)]
    if not found or p.combine == "streak":
        return found
    pickers = {"first": lambda: found[:1], "last": lambda: found[-1:],
               "highest_range": lambda: [max(found, key=lambda m: m.high)],
               "lowest_range": lambda: [min(found, key=lambda m: m.high)],
               "most_dissents": lambda: [max(found, key=lambda m: len(m.dissents))], "all": lambda: found}
    found = pickers[p.pick]()
    if p.shift:
        idx = [rows.index(m) + p.shift for m in found]
        found = [rows[i] for i in idx if 0 <= i < len(rows)]
    return found


def value(m: Meeting, measure: str, p: Plan) -> list[float] | None:
    if measure == "target_range":
        return [m.low, m.high]
    if measure == "dissent_votes":
        return [float(len(m.dissents))]
    if measure in ("preferred_change", "preferred_range"):
        want = {d.preferred_change for d in m.dissents if not p.dissenter or d.name.lower() == p.dissenter.lower()}
        if len(want) != 1 or None in want:
            return None
        w = want.pop()
        return [abs(w)] if measure == "preferred_change" else [m.low - m.change + w, m.high - m.change + w]
    v = getattr(m, measure, None)
    return None if v is None or not isinstance(v, float) else [v]


SOURCE = {"dissenters": "dissents", "dissent_votes": "dissents", "preferred_change": "dissents", "preferred_range": "dissents",
          "reserve_rate": "reserve_rate", "reverse_repo_rate": "reverse_repo_rate", "primary_credit_rate": "primary_credit_rate"}


def execute(p: Plan, rows: list[Meeting] | None = None) -> Outcome:
    rows = meetings() if rows is None else rows
    found = select(p, rows)
    if p.months and {m.date[:7] for m in rows}.isdisjoint(p.months):
        return Outcome(False, ["no_such_meeting"])
    counting = p.combine in ("count_meetings", "streak")
    if not found and not counting:
        return Outcome(False, ["no_matching_meeting"])
    if p.combine == "streak" and found:
        i = rows.index(found[0])
        n = 0
        while i + n < len(rows) and rows[i + n] in found:
            n += 1
        found = rows[i:i + n]
    out = Outcome(True, meetings_used=[m.date for m in found])
    kinds = {SOURCE.get(x, "decision") for x in (p.measure, p.minus) if x != "none"} or {"decision"}
    if p.dissent != "any" or p.dissenter:
        kinds.add("dissents")
    out.citations = [m.cites.get(k) or m.cites["decision"] for m in found for k in sorted(kinds)]

    if counting:
        out.numbers = [float(len(found))]
    elif p.combine.startswith("names") or p.measure == "dissenters":
        stance = p.dissent if p.dissent in ("easier", "tighter", "other") else None
        lists = [sorted({d.name for d in m.dissents if stance in (None, d.stance)}) for m in found]
        seen = Counter(n for x in lists for n in x)
        keep = {"names_repeated": lambda n: seen[n] > 1, "names_in_all": lambda n: seen[n] == len(lists),
                "names_only_in_last": lambda n: n in lists[-1] and not any(n in x for x in lists[:-1])}
        out.names = sorted(n for n in seen if keep.get(p.combine, lambda n: True)(n))
    elif p.measure == "date":
        out.dates = [m.date for m in found]
    elif p.measure == "action":
        acts = {m.action for m in found}
        if len(acts) == 1:
            out.action = acts.pop()
    else:
        vals = [value(m, p.measure, p) for m in found]
        if p.minus != "none":
            subs = [value(m, p.minus, p) for m in found]
            vals = [[a[-1] - b[-1]] if a and b else None for a, b in zip(vals, subs)]
        if any(v is None for v in vals):
            return Outcome(False, ["value_not_stated"])
        if p.combine == "total":
            out.numbers = [abs(sum(v[-1] for v in vals))]
        elif p.combine == "difference":
            if len(vals) < 2:
                return Outcome(False, ["needs_two_meetings"])
            out.numbers = [abs(vals[-1][-1] - vals[0][-1])]
        elif len(vals) == 1 or all(v == vals[0] for v in vals):
            out.numbers = vals[0]
        else:
            return Outcome(False, ["more_than_one_answer"])
        if p.measure == "change" or p.minus != "none":
            out.numbers = [abs(x) for x in out.numbers]  # sizes and gaps, not signed moves
        out.numbers = [round(x, 4) for x in out.numbers]
    if not (out.numbers or out.names or out.dates or out.action != "not_applicable"):
        return Outcome(False, ["empty_signal"])
    return out
