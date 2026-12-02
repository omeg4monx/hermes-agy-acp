#!/usr/bin/env bash
# ZW4RT HERMES MOD · powered by OMEG4MON
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="python3"
if ! "$PY" -c "import openai" >/dev/null 2>&1; then
  for cand in "$HOME"/.hermes/installs/*/environments/*/venv/bin/python3; do
    if [[ -x "$cand" ]] && "$cand" -c "import openai" >/dev/null 2>&1; then
      PY="$cand"
      break
    fi
  done
fi
exec "$PY" "$ROOT/tests/test_acp_v3.py" "$@"
