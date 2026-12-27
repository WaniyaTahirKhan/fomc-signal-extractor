#!/bin/bash
# Fetch models and run each benchmark as soon as what it needs is available. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1
PY=.venv/bin/python
say() { echo "[$(date +%H:%M:%S)] $*"; }

say "stress test"; $PY scripts/stress_verifier.py
say "retrieval models"
$PY - <<'PYEOF'
import time
from huggingface_hub import snapshot_download
for r in ("BAAI/bge-small-en-v1.5", "cross-encoder/ms-marco-MiniLM-L-6-v2"):
    for attempt in range(30):  # ride out dropped connections
        try:
            snapshot_download(r, ignore_patterns=["*.onnx", "onnx/*", "openvino/*", "*.bin", "*.h5", "*.msgpack", "*.ot"])
            break
        except Exception as e:
            print(f"retry {attempt + 1}: {type(e).__name__}", flush=True)
            time.sleep(20)
    else:
        raise SystemExit(f"could not download {r}")
PYEOF
say "retrieval benchmark"; HF_HUB_OFFLINE=1 $PY -m sigx.evaluate retrieval
CHUNK=$($PY -c "
import json
r = [x for x in json.load(open('results/retrieval.json')) if x['mode'] == 'hybrid+rerank' and x['date_filter']]
print(max(r, key=lambda x: (x['dev']['recall4'], x['dev']['mrr']))['chunk'])")
say "chunk size chosen on dev: $CHUNK"
for M in ${MODELS:-qwen2.5:3b}; do
  say "pull $M"
  for try in $(seq 30); do ollama pull "$M" >/dev/null 2>&1 && break; say "retry $try"; sleep 20; done
  ollama show "$M" >/dev/null
  say "end-to-end benchmark $M"; HF_HUB_OFFLINE=1 $PY -m sigx.evaluate e2e --models "$M" --chunk "$CHUNK"
  $PY scripts/report.py >/dev/null
done
say "done"
