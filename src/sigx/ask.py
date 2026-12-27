"""Answer any question: route it, plan it if it spans meetings, and return a cited answer or an abstention."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict

from .extract import ask_model
from .facts import meetings
from .pipeline import run
from .planner import PROMPT, Outcome, Plan, check_plan, execute, needs_plan
from .retrieval import Retriever


def lookup(question: str, retriever: Retriever, model: str) -> Outcome:
    r = run(question, retriever, model)
    ex, v = r.extraction, r.verdict
    if not v.accepted:
        return Outcome(False, v.reasons)
    return Outcome(True, [], ex.numbers, [n.split()[-1] for n in ex.names], [], ex.action,
                   sorted({c.date for c in v.citations}), v.citations)


def answer(question: str, retriever: Retriever, model: str) -> tuple[Outcome, Plan | None]:
    if not needs_plan(question):
        return lookup(question, retriever, model), None
    rows = meetings()
    plan, _ = ask_model(model, PROMPT.format(first=rows[0].date, last=rows[-1].date, question=question), Plan)
    if plan is None:
        return Outcome(False, ["plan_invalid"]), None
    bad = check_plan(question, plan)
    if bad:
        return Outcome(False, bad), plan
    if plan.route == "single":
        return lookup(question, retriever, model), plan
    if plan.route == "table":
        return execute(plan), plan
    if plan.route == "table_then_minutes":
        found = execute(plan.model_copy(update={"measure": "date", "combine": "each", "minus": "none"}))
        if not found.accepted or len(found.dates) != 1:
            return Outcome(False, found.reasons or ["more_than_one_meeting"]), plan
        when = time.strftime("%B %Y", time.strptime(found.dates[0], "%Y-%m-%d"))
        out = lookup(plan.questions[0].replace("{meeting}", when), retriever, model)
        out.citations = found.citations + out.citations
        return out, plan
    if plan.route == "compare_minutes":
        a, b = (lookup(q, retriever, model) for q in plan.questions)
        if not (a.accepted and b.accepted):
            return Outcome(False, sorted({"part_not_verified", *a.reasons, *b.reasons})), plan
        if len(a.numbers) != 1 or len(b.numbers) != 1:
            return Outcome(False, ["part_not_a_single_number"]), plan
        return Outcome(True, numbers=[round(abs(a.numbers[0] - b.numbers[0]), 4)],
                       meetings_used=a.meetings_used + b.meetings_used, citations=a.citations + b.citations), plan
    return Outcome(False, ["unsupported_question"]), plan


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask about FOMC meetings")
    ap.add_argument("question")
    ap.add_argument("--model", default="qwen2.5:3b", help="an Ollama model, or groq/<model id>")
    ap.add_argument("--show-plan", action="store_true")
    a = ap.parse_args()
    out, plan = answer(a.question, Retriever(), a.model)
    d = asdict(out)
    res = {"status": "ANSWER" if d.pop("accepted") else "ABSTAIN"} | {k: v for k, v in d.items() if v and v != "not_applicable"}
    if a.show_plan and plan:
        res["plan"] = plan.model_dump()
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
