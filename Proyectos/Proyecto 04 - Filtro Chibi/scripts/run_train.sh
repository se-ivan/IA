#!/usr/bin/env bash
# Entrena la LoRA chibi con MFLUX usando configs/train.json
# (los parámetros están explicados en docs/PARAMETROS_ENTRENAMIENTO.md).
set -euo pipefail

# =============================================================================
# === RUTAS Y PARÁMETROS ===
# =============================================================================
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN=".venv/bin/python"
MFLUX_TRAIN_BIN=".venv/bin/mflux-train"
TRAIN_CONFIG="configs/train.json"
DATASET_SCRIPT="scripts/prepare_chibi_dataset.py"
EXPECTED_TRAIN_IMAGES=22  # Si hay menos chibi_*.png en data/train, se prepara el dataset

cd "$PROJECT_DIR"

if [[ ! -x "$PYTHON_BIN" || ! -f "$MFLUX_TRAIN_BIN" ]]; then
  echo "No encuentro MFLUX en .venv. Sigue primero los pasos de instalación del README.md." >&2
  exit 1
fi

# =============================================================================
# === PREPARAR DATASET SI HACE FALTA ===
# =============================================================================
if "$PYTHON_BIN" -c 'import sys; from pathlib import Path; d = Path("data/train"); expected = int(sys.argv[1]); raise SystemExit(0 if len(list(d.glob("chibi_*.png"))) < expected else 1)' "$EXPECTED_TRAIN_IMAGES"; then
  echo "Preparando dataset chibi de licencia libre en data/train/..."
  "$PYTHON_BIN" "$DATASET_SCRIPT"
fi

# =============================================================================
# === ENTRENAR ===
# =============================================================================
exec "$PYTHON_BIN" "$MFLUX_TRAIN_BIN" --config "$TRAIN_CONFIG"
