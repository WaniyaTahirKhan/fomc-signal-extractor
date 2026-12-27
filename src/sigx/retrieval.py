"""BM25 + dense retrieval, reciprocal-rank fusion, cross-encoder reranking, meeting-date filter."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from rank_bm25 import BM25Okapi

from .ingest import ROOT, Chunk, chunk_doc, load_docs
from .textnorm import normalize, question_months

EMBEDDER = "BAAI/bge-small-en-v1.5"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CACHE = ROOT / "data" / "cache"


def tokens(s: str) -> list[str]:
    return re.findall(r"[a-z]+|\d+(?:[./-]\d+)*", normalize(s))


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, chunk_size: int = 1200, device: str | None = None):
        self.chunks = [c for d in load_docs() for c in chunk_doc(d, chunk_size)]
        texts = [c.indexed_text for c in self.chunks]
        self.bm25 = BM25Okapi([tokens(t) for t in texts])
        self.texts, self.device = texts, device
        self.months = np.array([c.date[:7] for c in self.chunks])

    # Models load on first use, so BM25-only runs need no downloads.
    @cached_property
    def embedder(self):
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(EMBEDDER, device=self.device)

    @cached_property
    def reranker(self):
        from sentence_transformers import CrossEncoder
        return CrossEncoder(RERANKER, device=self.device)

    @cached_property
    def emb(self) -> np.ndarray:
        key = hashlib.sha256((EMBEDDER + "\0".join(self.texts)).encode()).hexdigest()[:16]
        path = CACHE / f"emb-{key}.npy"
        if not path.exists():
            CACHE.mkdir(parents=True, exist_ok=True)
            np.save(path, self.embedder.encode(self.texts, batch_size=64, normalize_embeddings=True))
        return np.load(path)

    def search(self, question: str, k: int = 4, mode: str = "hybrid", rerank: bool = True,
               date_filter: bool = True, pool: int = 30) -> list[Hit]:
        allowed = np.ones(len(self.chunks), bool)
        months = question_months(question)
        if date_filter and months:
            allowed = np.isin(self.months, list(months))
            if not allowed.any():
                return []  # no meeting in that month: nothing can support an answer

        rankings = []
        if mode in ("bm25", "hybrid"):
            rankings.append(np.asarray(self.bm25.get_scores(tokens(question))))
        if mode in ("dense", "hybrid"):
            q = self.embedder.encode(QUERY_PREFIX + question, normalize_embeddings=True)
            rankings.append(self.emb @ q)
        fused = np.zeros(len(self.chunks))
        for s in rankings:
            order = np.argsort(-np.where(allowed, s, -np.inf), kind="stable")
            fused[order] += 1 / (60 + np.arange(1, len(order) + 1))
        fused[~allowed] = -1
        top = [i for i in np.argsort(-fused, kind="stable")[:pool if rerank else k] if allowed[i]]
        if rerank:
            scores = self.reranker.predict([(question, self.chunks[i].indexed_text) for i in top])
            pairs = sorted(zip(top, map(float, scores)), key=lambda p: -p[1])[:k]
        else:
            pairs = [(i, float(fused[i])) for i in top]
        return [Hit(self.chunks[i], s) for i, s in pairs]
