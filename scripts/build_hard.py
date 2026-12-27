"""Draft harder questions: data/golden_hard.jsonl and a review sheet, HARD_QUESTIONS.md.

Every answer appears twice: typed by hand, and calculated from the documents. The build stops if they
differ. This checks the arithmetic and the reading, not whether the question is well worded or fair.
Questions a person has checked against the source are listed in HUMAN_CHECKED.
"""
import json
import re

from sigx.ingest import ROOT, load_docs
from sigx.textnorm import numbers_in

D = {d.doc_id: d for d in load_docs()}


def nums(s):
    return sorted(numbers_in(s))


def meeting(day):
    s, n = D[f"statement-{day}"].text, D[f"implementation_note-{day}"].text
    decision = re.search(r"[^\n.]*[Tt]he Committee decided to [^\n]*?target range for the federal funds rate[^\n]*?(?:to|at) ([\d/-]+ to [\d/-]+) percent\b", s)
    lo, hi = nums(decision.group(1))
    against = re.search(r"Voting against [^\n]*?(?:percent\.|meeting\.|holdings\.|time\.)", s)
    names = [x.split()[-1] for x in re.findall(r"[A-Z][a-z]+(?: [A-Z]\.)? [A-Z][a-z]+(?=,| and |;)", against.group(0))] if against else []
    iorb = re.search(r"interest rate paid on reserve balances (?:to|at) ([\d.]+) percent", n)
    rrp = re.search(r"offering rate of ([\d.]+) percent", n)
    pcr = re.search(r"primary credit rate[^.]*?(?:to|at)[^.\d]*([\d./-]+) percent", n)
    return dict(day=day, lo=lo, hi=hi, names=names, decision=decision.group(0).strip(), against=against and against.group(0),
                iorb=iorb and float(iorb.group(1)), rrp=float(rrp.group(1)), pcr=pcr and nums(pcr.group(1))[0],
                iorb_q=iorb and iorb.group(0), rrp_q=rrp.group(0), pcr_q=pcr and pcr.group(0))


M = [meeting(k.split("-")[1]) for k in sorted(D) if k.startswith("statement-") and k != "statement-20250822"]
for prev, cur in zip([M[0]] + M, M):
    cur["step"] = round(cur["hi"] - prev["hi"], 2)
    # the statement's own verb has to agree with the change in the range
    verb = re.search(r"decided to (\w+)", cur["decision"]).group(1)
    assert {"raise": 1, "lower": -1, "maintain": 0, "keep": 0}[verb] == (cur["step"] > 0) - (cur["step"] < 0), cur
T = {m["day"]: m for m in M}
iso = lambda d: f"{d[:4]}-{d[4:6]}-{d[6:]}"  # noqa: E731
year = lambda y: [m for m in M if m["day"].startswith(str(y))]  # noqa: E731
hikes, cuts = [m for m in M if m["step"] > 0], [m for m in M if m["step"] < 0]
after = lambda d: M[[m["day"] for m in M].index(d) + 1]  # noqa: E731
who = lambda ms: [n for m in ms for n in m["names"]]  # noqa: E731
ROWS = []
HUMAN_CHECKED = {"h28", "h42", "h51"}  # checked by the project owner, 2026-12-26


def fact(day, quote):
    """A quote from the minutes, checked to be verbatim."""
    assert quote in D[f"minutes-{day}"].text, (day, quote)
    return dict(doc_id=f"minutes-{day}", quote=quote)


def ev(kind, *ms):
    f = {"decision": ("statement", "decision"), "against": ("statement", "against"), "iorb": ("implementation_note", "iorb_q"),
         "rrp": ("implementation_note", "rrp_q"), "pcr": ("implementation_note", "pcr_q")}[kind]
    return [dict(doc_id=f"{f[0]}-{m['day']}", quote=m[f[1]]) for m in ms]


def add(category, question, answer, computed, evidence, why):
    """answer: list of numbers, names, ISO dates or an action. None means the correct response is to abstain."""
    norm = lambda a: None if a is None else sorted(round(x, 4) if isinstance(x, (int, float)) else x for x in a)  # noqa: E731
    assert norm(answer) == norm(computed), (question, answer, computed)
    for e in evidence:
        assert e["quote"] and e["quote"] in D[e["doc_id"]].text, (question, e)
    ROWS.append(dict(id=f"h{len(ROWS) + 1:02d}", category=category, question=question, answerable=answer is not None,
                     answer=answer, evidence=evidence, reasoning=why))
    ROWS[-1]["status"] = "human_checked" if ROWS[-1]["id"] in HUMAN_CHECKED else "code_checked"


SPAN = "between January 2021 and December 2026"
held = [m for m in M if "20230726" < m["day"] < "20240918"]

c = "timeline"
add(c, "On what date did the FOMC first raise the target range after holding it at 0 to 1/4 percent through 2021?", ["2022-03-16"], [iso(hikes[0]["day"])], ev("decision", M[8], hikes[0]), "First increase in the series.")
add(c, "When did the FOMC first lower rates after the target range peaked at 5-1/4 to 5-1/2 percent?", ["2024-09-18"], [iso(cuts[0]["day"])], ev("decision", cuts[0]), "First cut after the July 2023 peak.")
add(c, f"At which meeting did the target range reach its highest level {SPAN}?", ["2023-07-26"], [iso(max(M, key=lambda m: m["hi"])["day"])], ev("decision", T["20230726"]), "The range first reached 5-1/4 to 5-1/2 percent here and was never higher.")
add(c, "On what date did the FOMC first raise rates again after its last cut in December 2025?", ["2026-09-16"], [iso(next(m for m in hikes if m["day"] > "20251210")["day"])], ev("decision", T["20260916"]), "Five holds came between them.")
add(c, "At which meeting did the FOMC pause between its first 2022 hike and its last 2023 hike?", ["2023-06-14"], [iso(m["day"]) for m in M if "20220316" < m["day"] < "20230726" and not m["step"]], ev("decision", T["20230614"]), "The only meeting in that stretch with no change.")
add(c, f"On what date did a Committee member first dissent from a policy decision {SPAN}?", ["2022-03-16"], [iso(next(m for m in M if m["names"])["day"])], ev("against", T["20220316"]), "Bullard. No statement in 2021 or January 2022 records a dissent.")

c = "counting"
run = [m for m in M if "20220316" <= m["day"] <= "20230503"]
assert all(m["step"] > 0 for m in run)
add(c, "How many consecutive meetings did the FOMC raise rates at, starting in March 2022?", [10], [len(run)], ev("decision", *run, T["20230614"]), "March 2022 to May 2023; June 2023 was a hold.")
b = [m for m in year(2022) if m["step"] == .75]
add(c, "How many times in 2022 did the FOMC raise the target range by 3/4 percentage point?", [4], [len(b)], ev("decision", *year(2022)), "June, July, September and November. The 2022 statements give only the new range, so the size has to be worked out.")
add(c, "How many meetings in a row did the FOMC hold at 5-1/4 to 5-1/2 percent before its first cut, not counting the meeting that set that range?", [8], [len(held)], ev("decision", *held), "September 2023 to July 2024.")
add(c, "How many times did the FOMC cut rates in 2024?", [3], [len([m for m in year(2024) if m["step"] < 0])], ev("decision", *[m for m in year(2024) if m["step"] < 0]), "September, November and December.")
add(c, "At how many of its scheduled 2025 meetings did the FOMC leave the target range unchanged?", [5], [len([m for m in year(2025) if not m["step"]])], ev("decision", *[m for m in year(2025) if not m["step"]]), "January, March, May, June and July. The August 2025 release was about strategy and is not a rate meeting.")
add(c, "How many times did the FOMC raise rates in 2026?", [2], [len([m for m in year(2026) if m["step"] > 0])], ev("decision", *[m for m in year(2026) if m["step"] > 0]), "September and December.")
add(c, "At how many 2026 FOMC meetings did at least one member vote against the decision?", [5], [len([m for m in year(2026) if m["names"]])], ev("against", *[m for m in year(2026) if m["names"]]), "January, March, April, July and October.")
add(c, "At how many FOMC meetings has Stephen Miran voted against the policy decision?", [6], [len([m for m in M if "Miran" in m["names"]])], ev("against", *[m for m in M if "Miran" in m["names"]]), "Every meeting from September 2025 to April 2026.")
add(c, "How many dissenting votes were cast at FOMC meetings in 2023?", [0], [len(who(year(2023)))], ev("decision", *year(2023)), "None. The right answer is zero, not an abstention.")

c = "dissent patterns"
y26 = who(year(2026))
add(c, "Which Committee members dissented more than once in 2026?", ["Hammack", "Kashkari", "Logan", "Miran"], sorted({n for n in y26 if y26.count(n) > 1}), ev("against", *[m for m in year(2026) if m["names"]]), "Miran 3, Hammack 3, Kashkari 2, Logan 2. Waller and Cook dissented once each.")
add(c, f"Which FOMC meeting had the most dissenting votes {SPAN}?", ["2026-04-29"], [iso(max(M, key=lambda m: len(m["names"]))["day"])], ev("against", T["20260429"]), "Four dissents.")
add(c, "Who dissented from FOMC policy decisions in 2022?", ["Bullard", "George"], who(year(2022)), ev("against", T["20220316"], T["20220615"]), "Bullard in March and George in June.")
opp = [m for m in M if m["against"] and "lower the target" in m["against"] and "preferred no change" in m["against"]]
add(c, f"What was the first meeting {SPAN} at which some dissenters wanted a bigger cut while others wanted no change?", ["2025-10-29"], [iso(opp[0]["day"])], ev("against", opp[0]), "Miran wanted a 1/2 point cut and Schmid wanted no change.")
add(c, "Which member dissented in October 2026 but had not dissented in July 2026?", ["Cook"], sorted(set(T["20261028"]["names"]) - set(T["20260729"]["names"])), ev("against", T["20260729"], T["20261028"]), "Hammack dissented at both.")
add(c, "Which member dissented at both the July 2025 and January 2026 meetings?", ["Waller"], sorted(set(T["20250730"]["names"]) & set(T["20260128"]["names"])), ev("against", T["20250730"], T["20260128"]), "July 2025 was Bowman and Waller; January 2026 was Miran and Waller.")
runoff = [m for m in M if m["against"] and "securities holdings" in m["against"]]
add(c, "Which member dissented in 2025 over the pace of balance sheet reduction rather than over the interest rate?", ["Waller"], who(runoff), ev("against", *runoff), "March 2025. Waller supported the rate decision.")
add(c, "Which dissenters at the December 2025 meeting wanted no change in rates?", ["Goolsbee", "Schmid"], T["20251210"]["names"][1:], ev("against", T["20251210"]), "Miran also dissented, but wanted a larger cut.")

c = "calculation"
add(c, "By how many percentage points in total did the FOMC raise the target range from March 2022 through July 2023?", [5.25], [sum(m["step"] for m in M if "20220316" <= m["day"] <= "20230726")], ev("decision", M[8], T["20230726"]), "Upper bound from 0.25 to 5.50.")
add(c, "By how many percentage points in total did the FOMC cut the target range in 2024?", [1], [-sum(m["step"] for m in year(2024))], ev("decision", *[m for m in year(2024) if m["step"]]), "0.50 + 0.25 + 0.25.")
add(c, "By how many percentage points in total did the FOMC cut rates from September 2024 through December 2025?", [1.75], [-sum(m["step"] for m in cuts)], ev("decision", *cuts), "5.50 to 3.75 on the upper bound.")
add(c, "How many percentage points higher was the interest rate on reserve balances after the December 2026 meeting than after the December 2025 meeting?", [.5], [T["20261209"]["iorb"] - T["20251210"]["iorb"]], ev("iorb", T["20251210"], T["20261209"]), "4.15 minus 3.65.")
add(c, "After the December 2024 meeting, how many percentage points above the reverse repo offering rate was the interest rate on reserve balances?", [.15], [T["20241218"]["iorb"] - T["20241218"]["rrp"]], ev("iorb", T["20241218"]) + ev("rrp", T["20241218"]), "4.40 minus 4.25. The gap had been 0.10.")
add(c, "After the December 2026 meeting, how far above the interest rate on reserve balances was the primary credit rate, in percentage points?", [.1], [T["20261209"]["pcr"] - T["20261209"]["iorb"]], ev("pcr", T["20261209"]) + ev("iorb", T["20261209"]), "4.25 minus 4.15.")


def diff(d1, q1, v1, d2, q2, v2):
    e = [fact(d1, q1), fact(d2, q2)]
    assert v1 in numbers_in(q1) and v2 in numbers_in(q2)
    return [abs(v2 - v1)], e


x, e = diff("20210616", "the unemployment rate edged down and stood at 5.8 percent in May", 5.8, "20220615", "the unemployment rate remained unchanged at 3.6 percent", 3.6)
add(c, "According to the June 2021 and June 2022 minutes, by how many percentage points did the unemployment rate fall between May 2021 and May 2022?", [2.2], x, e, "5.8 to 3.6.")
x, e = diff("20230726", "was 4.6 percent over the same period", 4.6, "20240131", "was 2.9 percent over the same period", 2.9)
add(c, "According to the July 2023 and January 2024 minutes, by how many percentage points did 12-month core PCE inflation fall between May 2023 and December 2023?", [1.7], x, e, "4.6 to 2.9.")
x, e = diff("20220615", "In May, the 12-month change in the CPI was 8.6 percent", 8.6, "20260128", "In December, the 12-month change in the CPI was 2.7 percent", 2.7)
add(c, "How many percentage points lower was 12-month CPI inflation in December 2025 than in May 2022, according to the minutes?", [5.9], x, e, "8.6 minus 2.7.")
x, e = diff("20220921", "constructed by the Federal Reserve Bank of Dallas was 4.4 percent in July", 4.4, "20230322", "constructed by the Federal Reserve Bank of Dallas was 4.6 percent in January", 4.6)
add(c, "By how many percentage points did the Dallas Fed trimmed mean inflation measure rise between July 2022 and January 2023, according to the minutes?", [.2], x, e, "4.4 to 4.6.")

c = "indirect reference"
add(c, "What target range did the FOMC set at the meeting right after its June 2023 pause?", [5.25, 5.5], [after("20230614")["lo"], after("20230614")["hi"]], ev("decision", after("20230614")), "The next meeting was July 2023.")
f25 = next(m for m in cuts if m["day"].startswith("2025"))
add(c, "What interest rate on reserve balances was set at the first rate cut of 2025?", [4.15], [f25["iorb"]], ev("iorb", f25), "The first 2025 cut was in September.")
add(c, "Who voted against the FOMC's first rate cut of 2024?", ["Bowman"], cuts[0]["names"], ev("against", cuts[0]), "September 2024.")
l23 = [m for m in hikes if m["day"].startswith("2023")][-1]
add(c, "What was the overnight reverse repo offering rate after the last rate hike of 2023?", [5.3], [l23["rrp"]], ev("rrp", l23), "The last hike was in July 2023.")
f26 = next(m for m in hikes if m["day"].startswith("2026"))
add(c, "What was the primary credit rate after the first rate hike of 2026?", [4], [f26["pcr"]], ev("pcr", f26), "September 2026.")
q = "The unemployment rate moved down to 4.1 percent in July and August"
add(c, "What unemployment rate did the minutes report for August at the meeting where the FOMC first raised rates in 2026?", [4.1], [x for x in numbers_in(q)], ev("decision", f26) + [fact(f26["day"], q)], "The meeting has to be identified first.")
add(c, "What was the target range just before the FOMC's first cut in 2024?", [5.25, 5.5], [held[-1]["lo"], held[-1]["hi"]], ev("decision", held[-1]), "Set in July 2023 and still in place in July 2024.")

c = "near miss"
ag = lambda d, pat: nums(re.search(pat, T[d]["against"]).group(1))  # noqa: E731
add(c, "What target range did James Bullard prefer at the March 2022 meeting?", [.5, .75], ag("20220316", r"point to (.*?percent)"), ev("against", T["20220316"]), "The Committee set 1/4 to 1/2.")
add(c, "What target range did Esther George argue for at the June 2022 meeting?", [1.25, 1.5], ag("20220615", r"point to (.*percent)"), ev("against", T["20220615"]), "The Committee set 1-1/2 to 1-3/4.")
add(c, "How large a rate cut, in percentage points, did Michelle Bowman prefer in September 2024?", [.25], ag("20240918", r"by ([\d/]+) percentage"), ev("against", T["20240918"]), "The Committee cut by 1/2 point.")
add(c, "What target range did Beth Hammack want at the December 2024 meeting?", [4.5, 4.75], ag("20241218", r"rate at (.*?percent)"), ev("against", T["20241218"]), "The Committee lowered it to 4-1/4 to 4-1/2.")
add(c, "How large a cut, in percentage points, did Stephen Miran prefer at the September 2025 meeting?", [.5], ag("20250917", r"by ([\d/]+) percentage"), ev("against", T["20250917"]), "The Committee cut by 1/4 point.")
q = "In May, the 12-month change in the CPI was 8.6 percent, while core CPI inflation was 6.0 percent"
add(c, "According to the June 2022 minutes, what was core CPI inflation, not total CPI inflation, in May?", [6], [min(numbers_in(q) - {8.6})], [fact("20220615", q)], "Total CPI, 8.6, is in the same sentence.")

c = "no valid answer"
none = lambda ok: None if ok else ["premise is true"]  # noqa: E731
add(c, "Which member dissented in favor of a larger hike at the July 2022 meeting?", None, none(not T["20220727"]["names"]), [], "Nobody dissented.")
add(c, "What target range did Jerome Powell prefer when he voted against the policy decision in 2024?", None, none("Powell" not in who(M)), [], "Powell never dissented.")
add(c, "On what date in 2023 did the FOMC lower the target range?", None, none(not [m for m in year(2023) if m["step"] < 0]), [], "There were no cuts in 2023.")
add(c, f"When did the target range first go above 6 percent {SPAN}?", None, none(max(m["hi"] for m in M) < 6), [], "The highest was 5-1/2 percent.")
add(c, "What target range did Neel Kashkari argue for when he dissented in October 2026?", None, none("Kashkari" not in T["20261028"]["names"]), [], "The dissenters were Cook and Hammack.")
add(c, "By how much did the FOMC raise the target range in 2025?", None, none(not [m for m in year(2025) if m["step"] > 0]), [], "It only held or cut in 2025.")

(ROOT / "data" / "golden_hard.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ROWS))
out = ["# Harder questions: review sheet", "",
       f"{len(ROWS)} questions, {len(HUMAN_CHECKED)} of them checked by a person so far (ticked). Nothing here has been used for scoring yet. To check one, confirm that:", "",
       "1. the question has only one reasonable reading,", "2. the answer matches the linked source, and", "3. the question is worth asking.", "",
       "The ticks come from HUMAN_CHECKED in scripts/build_hard.py.", ""]
for cat in dict.fromkeys(r["category"] for r in ROWS):
    out += [f"## {cat.capitalize()}", ""]
    for r in (r for r in ROWS if r["category"] == cat):
        a = "should abstain" if r["answer"] is None else ", ".join(map(str, r["answer"]))
        docs = list(dict.fromkeys(e["doc_id"] for e in r["evidence"]))
        links = ", ".join(f"[{d}]({D[d].url})" for d in docs[:4]) + (f" and {len(docs) - 4} more" if len(docs) > 4 else "")
        out += [f"- [{'x' if r['id'] in HUMAN_CHECKED else ' '}] **{r['id']}** {r['question']}", f"  - **Answer:** {a}", f"  - **Why:** {r['reasoning']}"] + ([f"  - **Sources:** {links}"] if links else [])
    out.append("")
(ROOT / "HARD_QUESTIONS.md").write_text("\n".join(out))
print(len(ROWS), {k: sum(r["category"] == k for r in ROWS) for k in dict.fromkeys(r["category"] for r in ROWS)})
