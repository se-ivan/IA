#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "Este entorno requiere macOS en Apple Silicon." >&2
  exit 1
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "No encuentro $PYTHON_BIN. Instala Python 3.11+ o indica otra versión con PYTHON_BIN." >&2
  exit 1
fi

PYTHON_VERSION="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [[ "$("$PYTHON_BIN" -c 'import sys; print(int(sys.version_info >= (3, 11)))')" != "1" ]]; then
  echo "MFLUX requiere Python 3.11 o posterior; $PYTHON_BIN encontró $PYTHON_VERSION." >&2
  exit 1
fi

cd "$PROJECT_DIR"
"$PYTHON_BIN" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-macos.txt

echo "Entorno listo. Actívalo con: source .venv/bin/activate"
