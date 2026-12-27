"""None of these questions are in the hard set, so passing here says nothing about its score."""
import pytest

from sigx.facts import build, meetings, parse_dissents
from sigx.ingest import Doc, load_docs
from sigx.planner import Plan, check_plan, execute, needs_plan

BASE = dict(route="table", months=[], start="", end="", action="any", change_size=0, range_high=0, range_above=0, dissent="any",
            dissenter="", pick="all", shift=0, measure="none", minus="none", combine="each", questions=[])


def plan(**kw):
    return Plan(**(BASE | kw))


Y23 = dict(start="2023-01", end="2023-12")


@pytest.mark.parametrize("kw, field, want", [
    (dict(**Y23, action="raise", combine="count_meetings"), "numbers", [4]),
    (dict(**Y23, action="raise", pick="last", measure="date"), "dates", ["2023-07-26"]),
    (dict(**Y23, action="raise", measure="change", combine="total"), "numbers", [1]),
    (dict(start="2025-01", end="2025-12", action="lower", pick="last", shift=1, measure="action"), "action", "maintain"),
    (dict(start="2025-01", end="2025-12", action="lower", pick="first", measure="change"), "numbers", [.25]),
    (dict(start="2025-01", end="2025-12", measure="dissenters", combine="names_repeated"), "names", ["Miran", "Schmid", "Waller"]),
    (dict(months=["2025-10", "2025-12"], measure="dissenters", combine="names_only_in_last"), "names", ["Goolsbee"]),
    (dict(months=["2025-10", "2025-12"], measure="dissenters", combine="names_in_all"), "names", ["Miran", "Schmid"]),
    (dict(months=["2025-10"], dissenter="Miran", measure="preferred_range"), "numbers", [3.5, 3.75]),
    (dict(months=["2025-10"], dissent="tighter", measure="dissenters"), "names", ["Schmid"]),
    (dict(months=["2022-05", "2022-11"], measure="reserve_rate", combine="difference"), "numbers", [3]),
    (dict(months=["2023-02"], measure="target_range"), "numbers", [4.5, 4.75]),
    (dict(start="2024-09", action="lower", combine="streak"), "numbers", [3]),
    (dict(months=["2022-07"], measure="reserve_rate", minus="reverse_repo_rate"), "numbers", [.1]),
])
def test_execution(kw, field, want):
    out = execute(plan(**kw))
    assert out.accepted and getattr(out, field) == want
    assert out.citations


@pytest.mark.parametrize("kw, reason", [
    (dict(months=["2023-08"], measure="target_range"), "no_such_meeting"),
    (dict(**Y23, action="lower", pick="first", measure="date"), "no_matching_meeting"),
    (dict(months=["2023-02"], measure="dissenters"), "empty_signal"),
    (dict(months=["2021-01"], measure="reserve_rate"), "value_not_stated"),
    (dict(**Y23, measure="reserve_rate"), "more_than_one_answer"),
    (dict(months=["2026-12"], shift=1, measure="date"), "no_matching_meeting"),
])
def test_abstains(kw, reason):
    out = execute(plan(**kw))
    assert not out.accepted and out.reasons == [reason]


def test_counting_nothing_is_zero_not_an_abstention():
    out = execute(plan(**Y23, action="lower", combine="count_meetings"))
    assert out.accepted and out.numbers == [0]


@pytest.mark.parametrize("question, kw, reason", [
    ("How many hikes were there in 2023?", dict(start="2022-01", end="2023-12", combine="count_meetings"), "plan_ignored_the_year"),
    ("How many hikes were there in 2023?", dict(**Y23, action="lower", combine="count_meetings"), "plan_reversed_the_action"),
    ("How often did Waller dissent in 2025?", dict(start="2025-01", end="2025-12", combine="count_meetings"), "plan_dropped_a_person"),
    ("Who dissented in both October 2025 and December 2025?", dict(months=["2025-10"], measure="dissenters"), "plan_dropped_a_date"),
    ("Who dissented in October 2025 or after?", dict(months=["2025-10", "2025-12"], measure="dissenters"), "plan_invented_a_date"),
])
def test_plan_check_catches_a_misread_question(question, kw, reason):
    assert reason in check_plan(question, plan(**kw))


def test_plan_check_accepts_a_faithful_plan():
    assert check_plan("How many hikes were there in 2023?", plan(**Y23, action="raise", combine="count_meetings")) == []


def test_routing():
    assert not needs_plan("What target range did the FOMC set at its May 2022 meeting?")
    assert needs_plan("How many hikes were there in 2023?")


def test_every_citation_is_an_exact_slice_of_its_document():
    text = {d.doc_id: d.text for d in load_docs()}
    cites = [c for m in meetings() for c in m.cites.values()]
    assert len(cites) > 150 and all(text[c.doc_id][c.start:c.end] == c.quote for c in cites)


def test_mixed_dissents_are_split_by_person():
    t = ("Voting against this action were Ann B. Able, who preferred to lower the target range for the federal funds rate by "
         "1/2 percentage point at this meeting; and Cal D. Dole and Eve F. Fox, who preferred no change to the target range.")
    assert [(d.name, d.stance) for d in parse_dissents(t, -.25)] == [("Able", "easier"), ("Dole", "tighter"), ("Fox", "tighter")]


def test_build_rejects_documents_that_disagree():
    s = Doc("statement-1", "statement", "2030-01-01", "", "The Committee decided to maintain the target range for the federal funds rate at 4 to 4-1/4 percent.")
    n = Doc("implementation_note-1", "implementation_note", "2030-01-01", "", "in a target range of 4 to 4-1/2 percent.")
    with pytest.raises(ValueError, match="different ranges"):
        build([s, n])
