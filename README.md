# Verified market-event extraction

[![tests](https://github.com/WaniyaTahirKhan/fomc-signal-extractor/actions/workflows/tests.yml/badge.svg)](https://github.com/WaniyaTahirKhan/fomc-signal-extractor/actions/workflows/tests.yml)

Ask a question about Federal Reserve policy. Get back a structured signal with exact citations, or an abstention.
It runs fully locally at no cost. A hosted model can be swapped in for comparison.

**Corpus:** 144 FOMC documents (statements, implementation notes, minutes), January 2021 to December 2026.

## Why this is hard

FOMC statements are close to identical from one meeting to the next. The common failure is not an invented
number. It is a real quote from the wrong meeting, or the right meeting but the wrong rate. Checking that a
quote exists catches neither, so the verifier also checks the meeting date and which rate is being quoted.

## Pipeline

1. **Retrieve.** BM25 and `bge-small-en-v1.5` embeddings, merged with reciprocal rank fusion, limited to the
   meeting named in the question, then reranked by a cross-encoder.
2. **Extract.** Qwen 2.5 3B running locally, or a larger hosted model (GPT-OSS 120B on Groq) for comparison, constrained to a Pydantic JSON schema. It has
   to give its quote before its answer.
3. **Verify.** Plain Python, no model. A signal is withheld unless every quote is verbatim, every number and name
   is in a verified quote, and the meeting and the attribute match the question.

### Questions that span meetings

"How many times did rates go up in 2023?" cannot be answered from a few retrieved passages, so these take another path:

1. **Fact table** (`facts.py`). One row per meeting, read from the statement and implementation note with fixed patterns.
   Every value keeps its citation. The build stops if the two documents disagree.
2. **Plan** (`planner.py`). The model turns the question into a query plan. It never counts or does arithmetic.
3. **Check the plan.** Code confirms that the plan kept the dates, people and direction in the question.
4. **Run it.** Code runs the plan. Figures found only in the minutes go through the retrieve, extract, verify path above.

## Evaluation

- 100 questions: 80 answerable, 20 not (no such meeting, false premise, or not in the corpus).
- Settings are chosen on a dev split and reported on a held-out test split.
- Scoring is exact match. No LLM judge.
- An answer with no value in it, such as "nobody dissented", counts as an abstention. This rule and the reading of
  characters like "½" were both fixed after seeing the first hosted results; `results/REPORT-before-scoring-fix.md`
  keeps the original numbers.
- 52 harder questions (counting, comparing meetings, indirect references) are drafted in
  [HARD_QUESTIONS.md](HARD_QUESTIONS.md). The answers were written with AI help and
  matched against values calculated from the documents. The project owner spot-checked 3 of the 52 by hand. Not scored yet.

## Results

68 held-out questions, 55 with an answer and 13 without. Search is limited to the meeting named in the question.

| | GPT-OSS 120B (Groq) | Qwen 2.5 3B (local) | Qwen 2.5 3B + verifier |
|---|---|---|---|
| Correct | 55 | 30 | 7 |
| Wrong | 0 | 12 | 2 |
| Answers to unanswerable questions | 0 | 0 | 0 |
| Median time per question | 2.2 s | 9.7 s | 9.7 s |

The 120B model scores the same with and without the verifier.

- **The date filter mattered more than the search models.** It raised recall@4 from 33% to 65% for hybrid search with
  reranking. Reranking did not clearly improve recall@4.
- **The verifier trades recall for safety.** It cut the 3B model's wrong answers from 12 to 2, but also withheld 23 of its
  30 correct ones. In 14 of those the model gave no quote, so there was nothing to check.
- **The verifier did not help the 120B model here.** It made no mistakes to catch. This set is too easy to separate strong
  systems, which is why the harder questions exist.
- **On deliberately corrupted answers,** the verifier rejected all 358 and accepted all 80 valid ones.

Full tables, with confidence intervals and the runs without the date filter: [results/REPORT.md](results/REPORT.md)

## Run it

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m sigx.ingest
PYTHONPATH=src .venv/bin/python scripts/build_golden.py
.venv/bin/python -m pytest
scripts/run_benchmarks.sh
PYTHONPATH=src .venv/bin/python -m sigx.ask --show-plan "How many times did the FOMC raise rates in 2023?"
```

Needs [Ollama](https://ollama.com) running. The local model is about 1.9 GB.

For the hosted comparison, run `scripts/set_key.sh` once, then `scripts/run_groq.sh`. The key is kept in `.env`,
which git ignores.

## Limits

- The golden labels were drafted with AI help and checked by script against the source text. They need a human audit.
- The test split is small, so read the confidence intervals, not just the percentages.
- The stress test uses corruptions we thought of. The wrong-attribute check was added after that test exposed the
  gap, so its score there is not independent evidence.
- Known gap: the name check only looks for the last word of a name in the quote, so "two members" once passed as a name.
- The 3B model often fills in fields the question did not ask about, and the verifier then rejects the whole answer.
- The attribute check covers a fixed list of terms (`ATTRIBUTES` in `verify.py`).
- The hosted latency includes your network, and the local latency depends on your hardware.
- The planner was written after the harder questions were drafted, so its score on them will be optimistic. A fair test
  needs questions written by someone else and added afterwards.
- The plan check catches dropped dates, dropped people and a reversed direction. It cannot catch every misreading.
- One document family. Company filings would need their own schema and attribute list.
- These are extraction results, not evidence of a trading edge.
