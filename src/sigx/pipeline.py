"""Question in, verified signal or abstention out."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field

from .extract import Extraction, extract
from .retrieval import Hit, Retriever
from .verify import Verdict, verify


@dataclass
class Result:
    question: str
    extraction: Extraction | None
    verdict: Verdict
    hits: list[Hit]
    confidence: float  # reranker score of the best retrieved chunk
    ms: dict[str, float] = field(default_factory=dict)


def run(question: str, retriever: Retriever, model: str, min_confidence: float = float("-inf"), **search) -> Result:
    t0 = time.perf_counter()
    hits = retriever.search(question, **search)
    t1 = time.perf_counter()
    conf = hits[0].score if hits else float("-inf")
    if not hits or conf < min_confidence:
        reason = "no_matching_document" if not hits else "low_retrieval_confidence"
        return Result(question, None, Verdict(False, [reason]), hits, conf,
                      {"retrieve": (t1 - t0) * 1000, "extract": 0.0, "verify": 0.0})
    ex, llm_ms = extract(question, hits, model)
    t2 = time.perf_counter()
    v = verify(question, ex, hits)
    return Result(question, ex, v, hits, conf,
                  {"retrieve": (t1 - t0) * 1000, "extract": llm_ms, "verify": (time.perf_counter() - t2) * 1000})


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract a verified signal from FOMC documents")
    ap.add_argument("question")
    ap.add_argument("--model", default="qwen2.5:3b", help="an Ollama model, or groq/<model id>")
    a = ap.parse_args()
    r = run(a.question, Retriever(), a.model)
    out = {"status": "SIGNAL" if r.verdict.accepted else "ABSTAIN", "reasons": r.verdict.reasons}
    if r.verdict.accepted:
        out |= r.extraction.model_dump(include={"action", "numbers", "names", "answer"})
        out["citations"] = [asdict(c) for c in r.verdict.citations]
    out["latency_ms"] = {k: round(v, 1) for k, v in r.ms.items()}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
