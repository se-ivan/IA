#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

if [[ ! -x ".venv/bin/mflux-train" ]]; then
  echo "No encuentro MFLUX en .venv. Sigue primero los pasos de instalación del README.md." >&2
  exit 1
fi

exec .venv/bin/mflux-train --config configs/train.json
