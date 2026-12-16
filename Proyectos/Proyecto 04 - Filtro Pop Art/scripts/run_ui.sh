#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARGS=(--host "${HOST:-127.0.0.1}")
if [[ -n "${PORT:-}" ]]; then
  ARGS+=(--port "$PORT")
fi

if [[ -x "$PROJECT_DIR/.venv/bin/python" ]]; then
  PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
elif [[ -x "$HOME/.local/bin/python3.11" ]]; then
  PYTHON_BIN="$HOME/.local/bin/python3.11"
else
  echo "No encuentro un intérprete de Python 3 para iniciar la interfaz." >&2
  exit 1
fi

cd "$PROJECT_DIR"
exec "$PYTHON_BIN" app/server.py "${ARGS[@]}" "$@"
