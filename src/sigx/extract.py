"""Schema-constrained extraction with a local Ollama model, or a hosted one through Groq."""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Literal

import httpx
from pydantic import BaseModel, Field, ValidationError

from .ingest import ROOT
from .retrieval import CACHE, Hit

OLLAMA = "http://localhost:11434"
GROQ = "https://api.groq.com/openai/v1/chat/completions"
MAX_WAIT = 120  # seconds; a longer rate-limit wait means the daily quota is gone
Action = Literal["raise", "lower", "maintain", "not_applicable"]


class Evidence(BaseModel):
    source: int = Field(description="Number of the source the quote was copied from")
    quote: str = Field(description="Sentence copied character for character from that source")


class Extraction(BaseModel):
    """Evidence comes first so the model commits to a quote before it commits to a value."""
    evidence: list[Evidence]
    answerable: bool = Field(description="False if the sources do not state the answer")
    action: Action = Field(description="Rate action, only if the question asks about one")
    numbers: list[float] = Field(description="Numeric values that answer the question, as decimals")
    names: list[str] = Field(description="People who answer the question, if it asks who")
    answer: str = Field(description="One short sentence")


PROMPT = """You extract facts from Federal Reserve documents. Use only the sources below.

Rules:
- Copy each quote exactly from one source, as one complete sentence. Do not shorten or reword it.
- Write fractions as decimals in "numbers": 4-1/4 is 4.25. A range has two numbers, low then high.
- "numbers" holds only values the question asks for. Otherwise leave it empty. The same applies to "names".
- "action" is "not_applicable" unless the question asks whether rates were raised, lowered or maintained.
- If the sources do not state the answer, set "answerable" to false and leave the lists empty. Never guess.

{sources}

Question: {question}"""


def build_prompt(question: str, hits: list[Hit]) -> str:
    src = "\n\n".join(f"[Source {i}] {h.chunk.kind.replace('_', ' ')}, meeting of {h.chunk.date}\n{h.chunk.text}"
                      for i, h in enumerate(hits, 1))
    return PROMPT.format(sources=src, question=question)


class QuotaExhausted(RuntimeError):
    pass


def groq_key() -> str:
    key = os.environ.get("GROQ_API_KEY", "")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("GROQ_API_KEY="):
                key = line.split("=", 1)[1].strip()
    if not key:
        raise SystemExit("No Groq key found. Run scripts/set_key.sh first.")
    return key


def strict_schema(kind: type[BaseModel] = Extraction) -> dict:
    """Groq strict mode wants every object closed. The one $ref is inlined."""
    schema = kind.model_json_schema()
    if kind is Extraction:
        evidence = schema.pop("$defs")["Evidence"] | {"additionalProperties": False}
        schema["properties"]["evidence"]["items"] = evidence
    return schema | {"additionalProperties": False}


def request_body(model: str, prompt: str, kind: type[BaseModel] = Extraction) -> dict:
    messages = [{"role": "user", "content": prompt}]
    if model.startswith("groq/"):
        return {"model": model.removeprefix("groq/"), "messages": messages, "temperature": 0, "seed": 7,
                "max_completion_tokens": 1200, "reasoning_effort": "low",
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": kind.__name__.lower(), "strict": True, "schema": strict_schema(kind)}}}
    return {"model": model, "messages": messages, "stream": False, "format": kind.model_json_schema(),
            "keep_alive": "30m", "options": {"temperature": 0, "seed": 7, "num_ctx": 4096, "num_predict": 700}}


def call(model: str, body: dict) -> tuple[str, float]:
    """Returns (raw text, latency in ms). Time spent waiting for a rate limit is not counted."""
    if not model.startswith("groq/"):
        t = time.perf_counter()
        r = httpx.post(f"{OLLAMA}/api/chat", json=body, timeout=300)
        r.raise_for_status()
        return r.json()["message"]["content"], (time.perf_counter() - t) * 1000
    headers = {"Authorization": f"Bearer {groq_key()}"}
    for _ in range(20):
        t = time.perf_counter()
        try:
            r = httpx.post(GROQ, json=body, headers=headers, timeout=60)
        except httpx.TransportError:  # dropped connection or timeout
            time.sleep(10)
            continue
        ms = (time.perf_counter() - t) * 1000
        if r.status_code == 429:
            wait = float(r.headers.get("retry-after", 15))
            if wait > MAX_WAIT:
                raise QuotaExhausted(f"Groq's quota is used up; it asks to wait {wait / 60:.0f} minutes. "
                                     "Finished answers are saved, so running this again continues from here.")
            time.sleep(wait + 1)
            continue
        if r.status_code == 401:
            raise SystemExit("Groq rejected the key. Run scripts/set_key.sh again.")
        if r.is_error:
            raise RuntimeError(f"Groq error {r.status_code}: {r.text[:500]}")
        return r.json()["choices"][0]["message"]["content"] or "", ms
    raise QuotaExhausted("No answer from Groq after 20 tries (rate limits or a bad connection). Run this again later to continue.")


def extract(question: str, hits: list[Hit], model: str, use_cache: bool = True) -> tuple[Extraction | None, float]:
    """Returns (extraction, model latency in ms). None means the output broke the schema."""
    return ask_model(model, build_prompt(question, hits), Extraction, use_cache)


def ask_model(model: str, prompt: str, kind: type[BaseModel], use_cache: bool = True) -> tuple:
    """Send one schema-constrained request, or reuse the saved reply to an identical one."""
    body = request_body(model, prompt, kind)
    key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:24]
    path = CACHE / "llm" / f"{key}.json"
    if use_cache and path.exists():
        rec = json.loads(path.read_text())  # keeps the latency measured on the original call
    else:
        content, ms = call(model, body)
        rec = {"content": content, "ms": ms}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec))
    try:
        return kind.model_validate_json(rec["content"]), rec["ms"]
    except ValidationError:
        return None, rec["ms"]
