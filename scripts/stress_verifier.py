"""Corrupt known-good signals and count how many the verifier catches. Needs no model."""
import json
import re

from sigx.evaluate import RESULTS, golden
from sigx.extract import Evidence, Extraction
from sigx.ingest import chunk_doc, load_docs
from sigx.retrieval import Hit
from sigx.verify import verify

DOCS = {d.doc_id: d for d in load_docs()}
CHUNKS = {k: chunk_doc(d) for k, d in DOCS.items()}


def hit_for(doc_id, start, end):
    return next((Hit(c, 1.0) for c in CHUNKS[doc_id] if c.start <= start and c.end >= end), None)


def signal(g, quote=None, numbers=None, names=None, action=None):
    nums = g["numbers"] if numbers is None else numbers
    return Extraction(evidence=[Evidence(source=1, quote=quote or g["evidence"])], answerable=True,
                      action=action or g["action"], numbers=nums, names=g["names"] if names is None else names,
                      answer=" to ".join(map(str, nums)) or "see fields")


def bump_quote(q):
    """Change the last number in the quote, as a model does when it misremembers a figure."""
    ms = list(re.finditer(r"\d+(?:\.\d+)?", q))
    m = ms[-1]
    return q[:m.start()] + str(round(float(m.group(0)) + 1, 2)).removesuffix(".0") + q[m.end():]


def cases():
    G = [g for g in golden() if g["answerable"]]
    for g in G:
        h = hit_for(g["doc_id"], g["start"], g["end"])
        if h is None:
            yield "evidence split across chunks", None, None, None
            continue
        q = g["question"]
        yield "clean (should be accepted)", q, signal(g), [h]
        words = g["evidence"].split()
        yield "quote: one word dropped", q, signal(g, quote=" ".join(words[:3] + words[4:])), [h]
        if g["numbers"]:
            yield "number: off by 0.1", q, signal(g, numbers=[*g["numbers"][:-1], round(g["numbers"][-1] + .1, 2)]), [h]
            yield "number: off by 0.25", q, signal(g, numbers=[*g["numbers"][:-1], g["numbers"][-1] + .25]), [h]
            yield "number and quote both altered", q, signal(
                g, quote=bump_quote(g["evidence"]), numbers=[*g["numbers"][:-1], g["numbers"][-1] + 1]), [h]
        if g["names"]:
            yield "name: person not in quote", q, signal(g, names=["Jerome H. Powell"]), [h]
        if g["action"] != "not_applicable":
            yield "action: flipped", q, signal(g, action="lower" if g["action"] != "lower" else "raise"), [h]
        other = next((o for o in G if o["category"] == g["category"] and o["doc_id"] != g["doc_id"]), None)
        oh = other and hit_for(other["doc_id"], other["start"], other["end"])
        if oh:
            yield "real quote, wrong meeting", q, signal(other), [oh]
        if g["category"] == "reserve_rate":  # a true fact about a different rate, same meeting
            t = DOCS[g["doc_id"]].text
            m = re.search(r"[^\n]*reverse repurchase agreement operations[^\n]*?offering rate of ([\d.]+) percent", t)
            yield "real quote, wrong attribute", q, signal(g, quote=m.group(0), numbers=[float(m.group(1))]), [
                hit_for(g["doc_id"], m.start(), m.end())]


tally = {}
for name, q, ex, hits in cases():
    t = tally.setdefault(name, [0, 0])
    t[1] += 1
    t[0] += bool(ex and verify(q, ex, hits).accepted)
RESULTS.mkdir(exist_ok=True)
(RESULTS / "verifier_stress.json").write_text(json.dumps({k: {"accepted": a, "n": n} for k, (a, n) in tally.items()}, indent=1))
for k, (a, n) in tally.items():
    print(f"{k:34} accepted {a:3}/{n}")
