#!/bin/bash
# Benchmark the hosted model. Re-running continues where a quota stop left off.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src HF_HUB_OFFLINE=1
CHUNK=$(.venv/bin/python -c "
import json
r = [x for x in json.load(open('results/retrieval.json')) if x['mode'] == 'hybrid+rerank' and x['date_filter']]
print(max(r, key=lambda x: (x['dev']['recall4'], x['dev']['mrr']))['chunk'])")
.venv/bin/python -m sigx.evaluate e2e --models "${GROQ_MODEL:-groq/openai/gpt-oss-120b}" --chunk "$CHUNK"
.venv/bin/python scripts/report.py
