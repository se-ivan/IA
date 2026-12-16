#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MFLUX_BIN="$PROJECT_DIR/.venv/bin/mflux-generate-flux2-edit"

if [[ "$#" -lt 2 || "$#" -gt 3 ]]; then
  echo "Uso: $0 IMAGEN_ENTRADA \"INSTRUCCIÓN DE EDICIÓN\" [IMAGEN_SALIDA]" >&2
  echo "Opcional: LORA_PATH=/ruta/estilo.safetensors LORA_SCALE=1.0 STEPS=50 GUIDANCE=1.5" >&2
  exit 2
fi

INPUT_IMAGE="$1"
PROMPT="$2"
OUTPUT_IMAGE="${3:-$PROJECT_DIR/outputs/edited.png}"

if [[ ! -f "$INPUT_IMAGE" ]]; then
  echo "No encuentro la imagen de entrada: $INPUT_IMAGE" >&2
  exit 1
fi

if [[ ! -x "$MFLUX_BIN" ]]; then
  echo "No encuentro MFLUX en .venv. Sigue primero los pasos de instalación del README.md." >&2
  exit 1
fi

mkdir -p "$(dirname "$OUTPUT_IMAGE")"

ARGS=(
  --model flux2-klein-base-4b
  --image-paths "$INPUT_IMAGE"
  --prompt "$PROMPT"
  --steps "${STEPS:-50}"
  --guidance "${GUIDANCE:-1.5}"
  --quantize 8
  --low-ram
  --output "$OUTPUT_IMAGE"
)

if [[ -n "${LORA_PATH:-}" ]]; then
  if [[ ! -f "$LORA_PATH" ]]; then
    echo "No encuentro la LoRA: $LORA_PATH" >&2
    exit 1
  fi
  ARGS+=(--lora "$LORA_PATH" "${LORA_SCALE:-1.0}")
fi

exec "$MFLUX_BIN" "${ARGS[@]}"
