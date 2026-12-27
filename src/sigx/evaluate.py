"""Benchmark retrieval and end-to-end extraction on data/golden.jsonl.

Settings are chosen on the dev split. Headline numbers come from the test split only.
"""
from __future__ import annotations

import argparse
import json
import math
import re

import numpy as np

from .ingest import ROOT
from .pipeline import run
from .retrieval import Retriever
from .textnorm import normalize
from .verify import Verdict

RESULTS = ROOT / "results"
WRONG_COST = 3.0  # a wrong signal costs three times what a right one earns; abstaining costs nothing
GROUNDING = {"quote_not_in_source", "no_evidence", "number_not_in_quote", "answer_number_not_in_quote",
             "name_not_in_quote", "action_not_in_quote", "empty_signal"}


def golden() -> list[dict]:
    return [json.loads(line) for line in (ROOT / "data" / "golden.jsonl").read_text().splitlines()]


def surname(n: str) -> str:
    parts = re.findall(r"[a-z']+", normalize(n))
    return parts[-1] if parts else ""


def is_correct(g: dict, ex) -> bool:
    """Exact match on the field the question asks for. No partial credit and no LLM judge."""
    if not g["answerable"] or ex is None:
        return False
    if g["numbers"]:
        return sorted({round(x, 6) for x in ex.numbers}) == sorted({round(float(x), 6) for x in g["numbers"]})
    if g["names"]:
        return {surname(n) for n in ex.names} == {surname(n) for n in g["names"]}
    return ex.action == g["action"]


def wilson(k: int, n: int) -> list[float]:
    if not n:
        return [0.0, 1.0]
    z, p = 1.96, k / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(max(0, (mid - half) / (1 + z * z / n)), 3), round(min(1, (mid + half) / (1 + z * z / n)), 3)]


def pct(xs, q) -> float:
    return round(float(np.percentile(xs, q)), 1) if len(xs) else 0.0


# ---------------------------------------------------------------- retrieval

MODES = {"bm25": ("bm25", False), "dense": ("dense", False), "hybrid": ("hybrid", False),
         "hybrid+rerank": ("hybrid", True)}


def eval_retrieval(sizes=(600, 1200), modes=tuple(MODES)) -> list[dict]:
    import time
    rows = []
    for size in sizes:
        r = Retriever(size)
        for mode, rerank in (MODES[m] for m in modes):
            r.search("warm up the models for March 2023", mode=mode, rerank=rerank)
            for filt in (False, True):
                ranks, ms = {"dev": [], "test": []}, []
                for g in golden():
                    if not g["answerable"]:
                        continue
                    t = time.perf_counter()
                    hits = r.search(g["question"], k=10, mode=mode, rerank=rerank, date_filter=filt)
                    ms.append((time.perf_counter() - t) * 1000)
                    ranks[g["split"]].append(next(
                        (i for i, h in enumerate(hits, 1) if h.chunk.doc_id == g["doc_id"]
                         and h.chunk.start <= g["start"] and h.chunk.end >= g["end"]), math.inf))
                row = dict(chunk=size, mode=mode + ("+rerank" if rerank else ""), date_filter=filt,
                           p50_ms=pct(ms, 50), p95_ms=pct(ms, 95))
                for s, rk in ranks.items():
                    n = len(rk)
                    row[s] = dict(n=n, recall1=round(sum(x <= 1 for x in rk) / n, 3),
                                  recall4=round(sum(x <= 4 for x in rk) / n, 3),
                                  recall10=round(sum(x <= 10 for x in rk) / n, 3),
                                  mrr=round(sum(1 / x for x in rk) / n, 3))
                rows.append(row)
                print(size, row["mode"], filt, row["dev"], row["test"], flush=True)
    return rows


# --------------------------------------------------------------- end to end

def summarise(recs: list[dict]) -> dict:
    n_ans = sum(r["answerable"] for r in recs)
    n_un = len(recs) - n_ans
    emitted = [r for r in recs if r["emitted"]]
    right = sum(r["correct"] for r in emitted)
    wrong = len(emitted) - right
    false_sig = sum(not r["answerable"] for r in emitted)
    ungrounded = sum(r["ungrounded"] for r in emitted)
    lat = [r["ms"] for r in recs]
    return dict(n=len(recs), emitted=len(emitted), correct=right, wrong=wrong,
                precision=round(right / len(emitted), 3) if emitted else None, precision_ci=wilson(right, len(emitted)),
                recall=round(right / n_ans, 3), recall_ci=wilson(right, n_ans),
                false_signals=false_sig, unanswerable=n_un, ungrounded=ungrounded,
                score=round((right - WRONG_COST * wrong) / len(recs), 3), p50_ms=pct(lat, 50), p95_ms=pct(lat, 95))


def eval_e2e(models: list[str], chunk: int, search: dict) -> dict:
    retriever = Retriever(chunk)
    out = {}
    for model in models:
        hosted = model.startswith("groq/")
        # The free hosted tier allows about 100 calls a day, so hosted models run the main configuration only.
        for filt in (True,) if hosted else (False, True):
            if hosted:
                retriever.search("warm up the models for March 2023", **search)
            else:
                run("Warm up: what happened in March 2023?", retriever, model, date_filter=filt, **search)
            raws = []
            for g in golden():
                r = run(g["question"], retriever, model, date_filter=filt, **search)
                raws.append((g, r))
            for system in ("model only", "verified", "verified + threshold"):
                def records(split, thr=-math.inf):
                    recs = []
                    for g, r in raws:
                        if split and g["split"] != split:
                            continue
                        v: Verdict = r.verdict
                        ex = r.extraction
                        # "Nobody dissented" carries no value, so it is an abstention and not a signal.
                        said_yes = ex is not None and ex.answerable and bool(
                            ex.numbers or ex.names or ex.action != "not_applicable")
                        emit = said_yes if system == "model only" else v.accepted and r.confidence >= thr
                        recs.append(dict(id=g["id"], category=g["category"], answerable=g["answerable"], emitted=emit,
                                         correct=bool(emit and is_correct(g, r.extraction)),
                                         ungrounded=bool(emit and GROUNDING & set(v.reasons)),
                                         confidence=r.confidence, reasons=v.reasons, ms=sum(r.ms.values()),
                                         output=r.extraction.model_dump() if r.extraction else None))
                    return recs

                thr = -math.inf
                if system.endswith("threshold"):
                    cands = [-math.inf] + sorted(r["confidence"] for r in records("dev") if r["emitted"])
                    thr = max(cands, key=lambda t: (summarise(records("dev", t))["score"], -t))
                key = f"{model} | {'date filter' if filt else 'no filter'} | {system}"
                recs = records("test", thr)
                out[key] = dict(threshold=None if thr == -math.inf else round(thr, 3), dev=summarise(records("dev", thr)),
                                test=summarise(recs), test_records=recs)
                print(key, out[key]["threshold"], json.dumps(out[key]["test"]), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["retrieval", "e2e"])
    ap.add_argument("--models", nargs="+", default=["qwen2.5:3b", "qwen2.5:7b"])
    ap.add_argument("--chunk", type=int, default=1200)
    ap.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES))
    ap.add_argument("--sizes", nargs="+", type=int, default=[600, 1200])
    ap.add_argument("--k", type=int, default=4)
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    res = eval_retrieval(a.sizes, a.modes) if a.part == "retrieval" else eval_e2e(a.models, a.chunk, {"k": a.k})
    if a.part == "e2e":
        name = "e2e-" + "-".join(re.sub(r"[:/]", "-", m) for m in a.models)
    else:
        name = a.part if a.modes == list(MODES) else "retrieval-" + "-".join(a.modes)
    (RESULTS / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
