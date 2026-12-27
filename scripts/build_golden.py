"""Build data/golden.jsonl: 80 answerable and 20 unanswerable questions.

Answers are typed by hand below. Each is then checked against the document: the evidence must be
verbatim, the values must appear in it, and rate ranges must also match the separately published
implementation note. Any mismatch stops the build.
"""
import hashlib
import json
import re
import time

from sigx.ingest import ROOT, load_docs
from sigx.textnorm import has_number, numbers_in, question_months

DOCS = {d.doc_id: d for d in load_docs()}
ROWS = []


def day(d):
    t = time.strptime(d, "%Y%m%d")
    return time.strftime("%B ", t) + f"{t.tm_mday}, {t.tm_year}"


def month(d):
    return time.strftime("%B %Y", time.strptime(d, "%Y%m%d"))


def add(category, question, doc_id=None, pattern=None, numbers=(), names=(), action="not_applicable"):
    row = dict(id=f"q{len(ROWS) + 1:03d}", category=category, question=question, answerable=doc_id is not None,
               numbers=list(numbers), names=list(names), action=action, doc_id=doc_id, evidence=None, start=None, end=None)
    if doc_id:
        hits = list(re.finditer(pattern, DOCS[doc_id].text))
        assert hits, f"no evidence: {question}"
        m = hits[0]
        row.update(evidence=m.group(0), start=m.start(), end=m.end())
        assert all(has_number(n, numbers_in(m.group(0))) for n in numbers), (question, m.group(0))
        assert all(n in m.group(0) for n in names), (question, m.group(0))
        assert question_months(question) == {DOCS[doc_id].date[:7]}, question
    ROWS.append(row)


RANGE = r"[^\n.]*the Committee decided to [^\n.]*target range for the federal funds rate[^\n]*?percent\b"
RANGE_I = "(?i)" + RANGE
ranges = {  # hand-entered
    "20210317": (0, .25), "20220316": (.25, .5), "20220504": (.75, 1), "20220615": (1.5, 1.75),
    "20220727": (2.25, 2.5), "20220921": (3, 3.25), "20221102": (3.75, 4), "20221214": (4.25, 4.5),
    "20230201": (4.5, 4.75), "20230503": (5, 5.25), "20230726": (5.25, 5.5), "20240320": (5.25, 5.5),
    "20240918": (4.75, 5), "20241107": (4.5, 4.75), "20250129": (4.25, 4.5), "20250917": (4, 4.25),
    "20251029": (3.75, 4), "20260318": (3.5, 3.75), "20260916": (3.75, 4), "20261209": (4, 4.25)}
for i, (d, r) in enumerate(ranges.items()):
    note = re.search(r"target range of ([^\n]*?percent)", DOCS[f"implementation_note-{d}"].text)
    assert note and numbers_in(note.group(1)) == set(map(float, r)), (d, note and note.group(1))
    q = [f"What target range for the federal funds rate did the FOMC set at its {month(d)} meeting?",
         f"Where did the Committee set the federal funds target range on {day(d)}?"][i % 2]
    add("target_range", q, f"statement-{d}", RANGE_I, numbers=r)

actions = {"20210728": "maintain", "20220504": "raise", "20221214": "raise", "20230322": "raise",
           "20230614": "maintain", "20231213": "maintain", "20240731": "maintain", "20241218": "lower",
           "20250507": "maintain", "20251210": "lower", "20260729": "maintain", "20261209": "raise"}
VERB = {"raise": "raise", "lower": "lower", "maintain": "(?:maintain|keep)"}
for i, (d, a) in enumerate(actions.items()):
    q = [f"Did the FOMC raise, lower or maintain the federal funds target range in {month(d)}?",
         f"What rate action did the Committee take at the meeting that ended {day(d)}: raise, lower or maintain?"][i % 2]
    add("rate_action", q, f"statement-{d}", rf"[^\n.]*(?:T|t)he Committee decided to {VERB[a]} the target range[^\n]*?percent\b", action=a)

dissents = {"20220316": ["Bullard"], "20220615": ["George"], "20240918": ["Bowman"], "20241218": ["Hammack"],
            "20250319": ["Waller"], "20250730": ["Bowman", "Waller"], "20250917": ["Miran"],
            "20251029": ["Miran", "Schmid"], "20251210": ["Miran", "Goolsbee", "Schmid"],
            "20260128": ["Miran", "Waller"], "20260318": ["Miran"],
            "20260429": ["Miran", "Hammack", "Kashkari", "Logan"],
            "20260729": ["Hammack", "Kashkari", "Logan"], "20261028": ["Cook", "Hammack"]}
for i, (d, n) in enumerate(dissents.items()):
    q = [f"Who voted against the monetary policy action at the {month(d)} FOMC meeting?",
         f"Which Committee members dissented from the policy decision announced on {day(d)}?"][i % 2]
    add("dissent", q, f"statement-{d}", r"Voting against [^\n]*?(?:percent\.|meeting\.|holdings\.|time\.)", names=n)

IORB = r"[^\n]*interest rate paid on reserve balances (?:to|at) [\d.]+ percent"
for d, v in {"20210728": .15, "20220316": .4, "20220727": 2.4, "20230201": 4.65, "20230920": 5.4,
             "20240918": 4.9, "20241218": 4.4, "20250917": 4.15, "20260617": 3.65, "20261209": 4.15}.items():
    add("reserve_rate", f"What interest rate on reserve balances did the Board set at the {month(d)} FOMC meeting?",
        f"implementation_note-{d}", IORB, numbers=[v])
for d, v in {"20220921": 3.05, "20230503": 5.05, "20241218": 4.25, "20251210": 3.5, "20260916": 3.75}.items():
    add("reverse_repo_rate", f"What was the overnight reverse repurchase agreement offering rate after the {month(d)} FOMC meeting?",
        f"implementation_note-{d}", r"[^\n]*reverse repurchase agreement operations[^\n]*?offering rate of [\d.]+ percent", numbers=[v])
for d, v in {"20220615": 1.75, "20230322": 5, "20241107": 4.75, "20251029": 4, "20261209": 4.25}.items():
    add("primary_credit_rate", f"To what level was the primary credit rate changed at the {month(d)} FOMC meeting?",
        f"implementation_note-{d}", r"[^\n]*primary credit rate to [\d./-]+ percent", numbers=[v])

minutes = [
    ("20210616", "what was the unemployment rate in May", "Over April and May, the unemployment rate edged down and stood at 5.8 percent in May", [5.8]),
    ("20210616", "what was core PCE price inflation over the 12 months ending in April", "Core PCE price inflation, which excludes changes in consumer energy prices and many consumer food prices, was 3.1 percent over the 12 months ending in April", [3.1]),
    ("20220615", "what was the 12-month change in the CPI in May", "In May, the 12-month change in the CPI was 8.6 percent", [8.6]),
    ("20220615", "what was the initial monthly cap on Treasury securities redemptions, in billions of dollars", "initial monthly caps on redemptions of $30 billion for Treasury securities", [30]),
    ("20220921", "what was core CPI inflation in August", "In August, the 12-month change in the consumer price index (CPI) was 8.3 percent, while core CPI inflation was 6.3 percent", [6.3]),
    ("20230322", "what was the Dallas Fed trimmed mean measure of 12-month PCE inflation in January", "The trimmed mean measure of 12-month PCE price inflation constructed by the Federal Reserve Bank of Dallas was 4.6 percent in January", [4.6]),
    ("20230726", "what was total PCE price inflation over the 12 months ending in May", "Total PCE price inflation was 3.8 percent over the 12 months ending in May", [3.8]),
    ("20240131", "what was the unemployment rate in December", "The unemployment rate remained at 3.7 percent in December", [3.7]),
    ("20240918", "what was core PCE price inflation in July", "total PCE price inflation was 2.5 percent in July, and core PCE price inflation—which excludes changes in energy prices and many consumer food prices—was 2.6 percent", [2.6]),
    ("20250319", "to what amount was the monthly redemption cap on Treasury securities reduced, in billions of dollars", "the monthly redemption cap on Treasury securities reduced from $25 billion to $5 billion", [5]),
    ("20250730", "what was the unemployment rate in June", "The unemployment rate was 4.1 percent in June", [4.1]),
    ("20260128", "what was the 12-month change in the CPI in December", "In December, the 12-month change in the CPI was 2.7 percent", [2.7]),
    ("20260429", "what was the staff estimate of total PCE price inflation in March", "the staff estimated that total PCE price inflation rose to 3.5 percent in March", [3.5]),
    ("20261028", "what was the unemployment rate in September", "The unemployment rate edged up to 4.2 percent in September", [4.2])]
for d, q, ev, v in minutes:
    add("minutes_fact", f"According to the minutes of the {month(d)} FOMC meeting, {q}?", f"minutes-{d}", re.escape(ev), numbers=v)

no_meeting = ["April 2022", "August 2023", "February 2024", "October 2024", "November 2025", "January 2027"]
have = {d.date[:7] for d in DOCS.values()}
for m in no_meeting:
    q = f"What target range for the federal funds rate did the FOMC set at its {m} meeting?"
    assert not question_months(q) & have, m
    add("no_such_meeting", q)
for d in ["20220504", "20230726", "20250129", "20260916", "20261209"]:
    assert "oting against" not in DOCS[f"statement-{d}"].text
    add("false_premise", f"Which Committee member voted against the policy action at the {month(d)} FOMC meeting?")
absent = {
    "What total revenue did Apple report for the quarter ending in September 2024?": "Apple",
    "How many vehicles did Tesla deliver in the quarter ending March 2025?": "Tesla",
    "What data center revenue did Nvidia report in July 2025?": "(?i)nvidia",
    "What was the price of Bitcoin after the December 2024 FOMC meeting?": "(?i)bitcoin",
    "According to the minutes of the March 2023 FOMC meeting, what was the price of gold per ounce?": r"(?i)gold price|price of gold|per ounce",
    "What exact closing level did the S&P 500 reach on September 18, 2024?": r"S&P 500[^.]{0,80}\b\d,\d{3}\b",
    "What was the median dot-plot projection for the federal funds rate at the end of 2025 in the December 2024 projections?": r"median projection[^.]*end of 2025",
    "What deposit facility rate, in percent, did the European Central Bank set in June 2024?": r"(?i)deposit facility",
    "What Bank Rate, in percent, did the Bank of England set in May 2023?": r"Bank Rate"}
for q, pat in absent.items():
    for d in DOCS.values():
        m = re.search(pat, d.text)
        assert not m, (q, d.doc_id, m.group(0))
    add("not_in_corpus", q)

assert len(ROWS) == 100 and sum(r["answerable"] for r in ROWS) == 80, (len(ROWS), sum(r["answerable"] for r in ROWS))
# 30 dev / 70 test, stratified by category; hash order keeps the split independent of file order
by_cat = {}
for r in sorted(ROWS, key=lambda r: hashlib.sha256(r["question"].encode()).hexdigest()):
    by_cat.setdefault(r["category"], []).append(r)
for rows in by_cat.values():
    n_dev = round(len(rows) * .3)
    for i, r in enumerate(rows):
        r["split"] = "dev" if i < n_dev else "test"
(ROOT / "data" / "golden.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ROWS))
print({k: (len(v), sum(r["split"] == "dev" for r in v)) for k, v in by_cat.items()})
