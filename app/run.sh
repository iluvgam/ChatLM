#!/usr/bin/env bash
# ChatLM launcher (macOS / Linux): sets up a local environment on first run, then opens the app.
#   app/run.sh                     -> auto-picks the model (models/chatlm if present, else the base model)
#   app/run.sh --model path/to/model --port 8000
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -x ".venv/bin/python" ]; then
  echo "[ChatLM] Creating a local Python environment, one time only..."
  python3 -m venv .venv
  .venv/bin/python -m pip install --quiet --upgrade pip
  .venv/bin/python -m pip install --quiet -r app/requirements.txt
fi

exec .venv/bin/python app/server.py "$@"
