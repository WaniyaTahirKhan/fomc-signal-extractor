#!/bin/bash
# Save a Groq API key to .env, readable only by you. The key is not shown or kept in shell history.
set -euo pipefail
cd "$(dirname "$0")/.."
read -rsp "Paste your Groq API key, then press Return (nothing will show): " KEY; echo
[[ $KEY == gsk_* ]] || { echo "That doesn't look like a Groq key (they start with gsk_). Nothing saved."; exit 1; }
umask 077; rm -f .env; printf 'GROQ_API_KEY=%s\n' "$KEY" > .env
echo "Saved."
