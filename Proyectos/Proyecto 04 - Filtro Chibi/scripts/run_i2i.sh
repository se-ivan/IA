#!/usr/bin/env bash
# Aplica una edición imagen→imagen con FLUX.2 Klein (MFLUX), opcionalmente con la LoRA chibi.
#
# Uso:  ./scripts/run_i2i.sh IMAGEN_ENTRADA "INSTRUCCIÓN" [IMAGEN_SALIDA]
# Ejemplo con LoRA:
#   LORA_PATH=models/0000236_adapter.safetensors LORA_SCALE=0.85 STEPS=12 GUIDANCE=1.0 \
#     ./scripts/run_i2i.sh foto.png "chibi_style, ..." outputs/resultado.png
set -euo pipefail

# =============================================================================
# === RUTAS ===
# =============================================================================
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
MFLUX_BIN="$PROJECT_DIR/.venv/bin/mflux-generate-flux2-edit"
DEFAULT_OUTPUT_IMAGE="$PROJECT_DIR/outputs/edited.png"

# =============================================================================
# === PARÁMETROS DEL MODELO (fijos) ===
# =============================================================================
MODEL_NAME="flux2-klein-base-4b"  # Modelo base sobre el que se entrenó la LoRA
QUANTIZE_BITS=8                   # Pesos cuantizados a 8 bits (menos memoria)

# =============================================================================
# === PARÁMETROS DE GENERACIÓN (se pueden cambiar con variables de entorno) ===
# =============================================================================
STEPS="${STEPS:-50}"              # Pasos de difusión: más = más detalle y más lento
GUIDANCE="${GUIDANCE:-1.5}"       # Fuerza del prompt: 1.0 = una pasada por paso (rápido)
LORA_PATH="${LORA_PATH:-}"        # Adaptador .safetensors; vacío = sin LoRA
LORA_SCALE="${LORA_SCALE:-1.0}"   # Intensidad del estilo LoRA (0 = nada, 1 = completo)

# =============================================================================
# === ARGUMENTOS ===
# =============================================================================
if [[ "$#" -lt 2 || "$#" -gt 3 ]]; then
  echo "Uso: $0 IMAGEN_ENTRADA \"INSTRUCCIÓN DE EDICIÓN\" [IMAGEN_SALIDA]" >&2
  echo "Opcional: LORA_PATH=/ruta/estilo.safetensors LORA_SCALE=1.0 STEPS=50 GUIDANCE=1.5" >&2
  exit 2
fi

INPUT_IMAGE="$1"
PROMPT="$2"
OUTPUT_IMAGE="${3:-$DEFAULT_OUTPUT_IMAGE}"

# =============================================================================
# === VALIDACIONES ===
# =============================================================================
if [[ ! -f "$INPUT_IMAGE" ]]; then
  echo "No encuentro la imagen de entrada: $INPUT_IMAGE" >&2
  exit 1
fi

if [[ ! -x "$MFLUX_BIN" ]]; then
  echo "No encuentro MFLUX en .venv. Sigue primero los pasos de instalación del README.md." >&2
  exit 1
fi

if [[ -n "$LORA_PATH" && ! -f "$LORA_PATH" ]]; then
  echo "No encuentro la LoRA: $LORA_PATH" >&2
  exit 1
fi

# =============================================================================
# === EJECUCIÓN ===
# =============================================================================
mkdir -p "$(dirname "$OUTPUT_IMAGE")"

ARGS=(
  --model "$MODEL_NAME"
  --image-paths "$INPUT_IMAGE"
  --prompt "$PROMPT"
  --steps "$STEPS"
  --guidance "$GUIDANCE"
  --quantize "$QUANTIZE_BITS"
  --low-ram
  --output "$OUTPUT_IMAGE"
)

if [[ -n "$LORA_PATH" ]]; then
  ARGS+=(--lora "$LORA_PATH" "$LORA_SCALE")
fi

exec "$PYTHON_BIN" "$MFLUX_BIN" "${ARGS[@]}"
