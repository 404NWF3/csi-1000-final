#!/usr/bin/env bash
set -Eeuo pipefail
STARTUP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$STARTUP"
if [[ -z "${PYTHON:-}" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON=python
  else
    PYTHON=/opt/conda/bin/python
  fi
fi
"$PYTHON" -m pip install --no-index --find-links "$STARTUP/wheels" -r "$STARTUP/requirements.txt"
if [[ ! -e "$STARTUP/.env" ]]; then
  cp "$STARTUP/.env.example" "$STARTUP/.env"
fi
"$PYTHON" "$STARTUP/00_check_env.py"
