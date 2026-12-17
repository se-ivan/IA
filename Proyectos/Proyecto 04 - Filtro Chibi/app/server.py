#!/usr/bin/env python3
"""Servidor web local para aplicar la LoRA chibi con FLUX.2 Klein (MFLUX).

Usa únicamente la biblioteca estándar de Python para funcionar tanto dentro
de `.venv` (con MFLUX instalado) como fuera de él en Python 3.11–3.14.
"""

from __future__ import annotations

import argparse
import base64
import errno
import json
import mimetypes
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
import webbrowser
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# =============================================================================
# === RUTAS DEL PROYECTO ===
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent  # Carpeta raíz del proyecto
APP_DIR = Path(__file__).resolve().parent              # Carpeta app/
STATIC_DIR = APP_DIR / "static"                        # HTML, CSS y JS de la interfaz
MODELS_DIR = PROJECT_ROOT / "models"                   # Adaptadores LoRA (.safetensors) listos para usar
RUNS_DIR = PROJECT_ROOT / "runs"                       # Checkpoints ZIP del entrenamiento
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
UPLOADS_DIR = OUTPUTS_DIR / "uploads"                  # Imágenes que sube el usuario
GENERATIONS_DIR = OUTPUTS_DIR / "generations"          # Imágenes generadas + metadatos
TRAIN_CONFIG_PATH = PROJECT_ROOT / "configs" / "train.json"
TRAIN_DATA_DIR = PROJECT_ROOT / "data" / "train"
VAL_DATA_DIR = PROJECT_ROOT / "data" / "validation"

MFLUX_EDIT_COMMAND = "mflux-generate-flux2-edit"       # Ejecutable de MFLUX para editar imágenes
VENV_MFLUX_EDIT_BIN = PROJECT_ROOT / ".venv" / "bin" / MFLUX_EDIT_COMMAND
SETUP_SCRIPT = "./scripts/setup_macos.sh"
TRAIN_SCRIPT = "./scripts/run_train.sh"

# =============================================================================
# === LÍMITES DE ARCHIVOS ===
# =============================================================================
BYTES_PER_MB = 1024 * 1024
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
MAX_IMAGE_MB = 25                                      # Tamaño máximo de la imagen de entrada
MAX_IMAGE_BYTES = MAX_IMAGE_MB * BYTES_PER_MB
# La imagen llega en base64 (≈4/3 del tamaño) más un margen de 64 KB para el resto del JSON.
MAX_GENERATION_BODY_BYTES = 4 * ((MAX_IMAGE_BYTES + 2) // 3) + 64 * 1024
MAX_SMALL_JSON_BYTES = 1 * BYTES_PER_MB                # JSON pequeños (p. ej. extraer checkpoint)
MAX_INPUT_NAME_CHARS = 48                              # Caracteres del nombre original que se conservan

# =============================================================================
# === ESTILO CHIBI (LoRA) ===
# =============================================================================
TRIGGER_TOKEN = "chibi_style"                          # Palabra clave con la que se entrenó la LoRA
DEFAULT_PROMPT = (
    f"{TRIGGER_TOKEN}, transform this photo into a cute chibi anime illustration "
    "with oversized head, large expressive glossy eyes, compact stylized body, "
    "clean dark outlines and vibrant cel-shaded colors while preserving the "
    "subject's identity, hair, outfit, pose and main objects"
)

# =============================================================================
# === MODELOS PERMITIDOS ===
# =============================================================================
BASE_MODEL_ID = "flux2-klein-base-4b"                  # Modelo con el que se entrenó la LoRA
DISTILLED_MODEL_ID = "flux2-klein-4b"                  # Versión destilada: menos pasos, más rápida

ALLOWED_MODELS = {
    BASE_MODEL_ID: {
        "label": "FLUX.2 Klein Base 4B (entrenamiento / LoRA)",
        "default_steps": 50,
        "default_guidance": 1.5,
    },
    DISTILLED_MODEL_ID: {
        "label": "FLUX.2 Klein 4B Destilado (rápido, validar compatibilidad LoRA)",
        "default_steps": 4,
        "default_guidance": 1.0,
    },
}

# =============================================================================
# === VALORES POR DEFECTO Y LÍMITES DE GENERACIÓN ===
# (se usan cuando la petición no trae el campo; la interfaz envía los suyos)
# =============================================================================
DEFAULT_MODEL = BASE_MODEL_ID
DEFAULT_LORA_SCALE = 0.85        # Intensidad del estilo LoRA
LORA_SCALE_MIN = 0.0
LORA_SCALE_MAX = 2.0
STEPS_MIN = 1                    # Pasos de difusión (el defecto depende del modelo)
STEPS_MAX = 100
GUIDANCE_MIN = 1.0               # Fuerza del prompt (el defecto depende del modelo)
GUIDANCE_MAX = 10.0
DISTILLED_MODEL_GUIDANCE = 1.0   # El modelo destilado siempre usa guidance 1.0
DEFAULT_MAX_SIZE = 768           # Lado más largo de la salida en píxeles
DIMENSION_MULTIPLE = 16          # FLUX requiere ancho y alto múltiplos de 16
DEFAULT_QUANTIZE_BITS = 8        # Cuantización de los pesos
ALLOWED_QUANTIZE_BITS = (4, 8)
DEFAULT_LOW_RAM = True           # Modo de poca memoria de MFLUX
SEED_MIN = 1                     # Rango de la semilla aleatoria cuando no se indica una
SEED_MAX = 2_147_483_647
DEFAULT_INPUT_FILENAME = "imagen.png"

# =============================================================================
# === SERVIDOR, TRABAJOS Y PROGRESO ===
# =============================================================================
DEFAULT_HOST = "127.0.0.1"
FIRST_PORT = 8765                # Si no se indica --port, se prueban FIRST_PORT .. FIRST_PORT + PORT_SEARCH_COUNT - 1
PORT_SEARCH_COUNT = 10
JOB_LOG_LINES_IN_RESPONSE = 120  # Líneas de log que se devuelven al navegador
JOB_LOG_MAX_LINES = 400          # Al superar este número de líneas se recorta el log...
JOB_LOG_KEEP_LINES = 300         # ...dejando solo las últimas
JOB_ERROR_TAIL_LINES = 5         # Líneas de log incluidas en un mensaje de error
MFLUX_HELP_TIMEOUT_SECONDS = 15  # Tiempo máximo para comprobar que MFLUX arranca
PROGRESS_SAVING_PERCENT = 98.0   # Progreso mostrado al guardar la imagen
PROGRESS_MAX_PERCENT = 99.0      # Tope de progreso mientras MFLUX sigue trabajando
FILES_CACHE_CONTROL = "public, max-age=3600"  # Caché del navegador para imágenes (1 hora)

# =============================================================================
# === ESTADO EN MEMORIA (trabajos de generación) ===
# =============================================================================
_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, "GenerationJob"] = {}
_ACTIVE_JOB_ID: str | None = None  # Solo se permite una generación a la vez


@dataclass
class GenerationJob:
    """Estado de una generación: proceso de MFLUX, progreso, logs y resultado."""

    job_id: str
    status: str = "queued"  # queued | running | completed | failed
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    started_at: float | None = None
    finished_at: float | None = None
    progress: float | None = None
    progress_label: str = "Preparando generación..."
    command: list[str] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)
    error: str | None = None
    input_filename: str = ""
    output_filename: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    process: subprocess.Popen[str] | None = None

    def elapsed_seconds(self) -> float:
        if self.started_at is None:
            return 0.0
        end = self.finished_at if self.finished_at is not None else time.monotonic()
        return round(max(0.0, end - self.started_at), 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "created_at": self.created_at,
            "elapsed_seconds": self.elapsed_seconds(),
            "progress": self.progress,
            "progress_label": self.progress_label,
            "command": " ".join(shlex_quote(part) for part in self.command),
            "logs": self.logs[-JOB_LOG_LINES_IN_RESPONSE:],
            "error": self.error,
            "input_url": f"/files/uploads/{self.input_filename}" if self.input_filename else None,
            "output_url": (
                f"/files/generations/{self.output_filename}"
                if self.status == "completed" and self.output_filename
                else None
            ),
            "metadata": self.metadata,
        }


def shlex_quote(value: str) -> str:
    """Pone comillas a un argumento para mostrar el comando como en una terminal."""
    if not value or any(ch in value for ch in ' \t\n"\'\\$`!&|;<>()'):
        return "'" + value.replace("'", "'\"'\"'") + "'"
    return value


def ensure_dirs() -> None:
    """Crea las carpetas de modelos, subidas y generaciones si no existen."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    GENERATIONS_DIR.mkdir(parents=True, exist_ok=True)


def sanitize_filename(name: str, fallback: str = "archivo") -> str:
    """Deja solo letras, números, punto, guion y guion bajo en un nombre de archivo."""
    base = Path(name).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned or fallback


def clamp(value, minimum, maximum):
    """Limita value al rango [minimum, maximum]."""
    return max(minimum, min(maximum, value))


def detect_image_format_and_size(data: bytes) -> tuple[str | None, int | None, int | None]:
    """Detecta formato (png/jpg/webp) y dimensiones sin requerir Pillow."""
    # PNG
    if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n":
        width, height = struct.unpack(">II", data[16:24])
        return ".png", int(width), int(height)

    # JPEG
    if len(data) >= 4 and data[:2] == b"\xff\xd8":
        i = 2
        length = len(data)
        while i + 1 < length:
            while i < length and data[i] != 0xFF:
                i += 1
            while i < length and data[i] == 0xFF:
                i += 1
            if i >= length:
                break
            marker = data[i]
            i += 1
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                continue
            if i + 2 > length:
                break
            seg_len = struct.unpack(">H", data[i : i + 2])[0]
            if seg_len < 2 or i + seg_len > length:
                break
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                if seg_len >= 7:
                    height, width = struct.unpack(">HH", data[i + 3 : i + 7])
                    return ".jpg", int(width), int(height)
                break
            i += seg_len
        return ".jpg", None, None

    # WEBP
    if len(data) >= 30 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        chunk = data[12:16]
        if chunk == b"VP8X" and len(data) >= 30:
            w = 1 + int.from_bytes(data[24:27], "little")
            h = 1 + int.from_bytes(data[27:30], "little")
            return ".webp", w, h
        if chunk == b"VP8 " and len(data) >= 30:
            w = struct.unpack("<H", data[26:28])[0] & 0x3FFF
            h = struct.unpack("<H", data[28:30])[0] & 0x3FFF
            return ".webp", w, h
        if chunk == b"VP8L" and len(data) >= 25:
            bits = struct.unpack("<I", data[21:25])[0]
            w = (bits & 0x3FFF) + 1
            h = ((bits >> 14) & 0x3FFF) + 1
            return ".webp", w, h
        return ".webp", None, None

    return None, None, None


def compute_target_dimensions(
    width: int | None, height: int | None, max_size: int
) -> tuple[int | None, int | None]:
    """Escala dimensiones manteniendo aspecto y alineando a múltiplos de DIMENSION_MULTIPLE.

    Nunca agranda la imagen: si ya cabe en max_size se queda igual (solo se alinea).
    """
    if max_size <= 0 or not width or not height:
        return None, None
    longest_side = max(width, height)
    scale = min(1.0, max_size / float(longest_side))
    target_w = max(DIMENSION_MULTIPLE, round(width * scale / DIMENSION_MULTIPLE) * DIMENSION_MULTIPLE)
    target_h = max(DIMENSION_MULTIPLE, round(height * scale / DIMENSION_MULTIPLE) * DIMENSION_MULTIPLE)
    return target_w, target_h


def find_mflux_edit_bin() -> Path | None:
    """Busca MFLUX primero en .venv del proyecto y luego en el PATH del sistema."""
    if VENV_MFLUX_EDIT_BIN.is_file() and os.access(VENV_MFLUX_EDIT_BIN, os.X_OK):
        return VENV_MFLUX_EDIT_BIN
    system_bin = shutil.which(MFLUX_EDIT_COMMAND)
    if system_bin:
        return Path(system_bin)
    return None


def detect_python_setup_command() -> str:
    """Devuelve el comando de instalación sugerido según el Python disponible."""
    for candidate in ("python3.12", "python3.13", "python3.11"):
        found = shutil.which(candidate)
        if found:
            if candidate == "python3.12":
                return SETUP_SCRIPT
            return f"PYTHON_BIN={found} {SETUP_SCRIPT}"
    local_py311 = Path.home() / ".local" / "bin" / "python3.11"
    if local_py311.is_file():
        return f"PYTHON_BIN={local_py311} {SETUP_SCRIPT}"
    return f"PYTHON_BIN=python3.12 {SETUP_SCRIPT}"


@lru_cache(maxsize=4)
def inspect_mflux(mflux_bin: Path) -> tuple[str, str | None]:
    """Ejecuta `MFLUX --help` y devuelve (texto de ayuda, error o None)."""
    try:
        proc = subprocess.run(
            [str(mflux_bin), "--help"],
            capture_output=True,
            text=True,
            timeout=MFLUX_HELP_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "", "MFLUX tardó demasiado al iniciar. Reinicia la interfaz desde Terminal."
    except OSError as exc:
        return "", f"No se puede ejecutar MFLUX: {exc}"
    output = proc.stdout + "\n" + proc.stderr
    if proc.returncode == 0:
        return output, None
    if "No Metal device available" in output:
        return "", (
            "MFLUX necesita acceso a la GPU Metal. Abre Abrir-Chibi.command desde Finder "
            "en tu Mac para ejecutarlo en una sesión normal de Terminal."
        )
    details = output.strip().splitlines()
    return "", f"MFLUX no pudo iniciar: {details[-1] if details else proc.returncode}"


def mflux_status(mflux_bin: Path | None) -> tuple[str, str | None]:
    """Indica qué opción usa MFLUX para la LoRA ("lora" o "lora-paths") o por qué no está disponible."""
    if mflux_bin is None:
        return "unavailable", "Instala MFLUX para usar FLUX.2 Klein."
    help_text, error = inspect_mflux(mflux_bin)
    if error:
        return "unavailable", error
    if re.search(r"--lora(?:\s|,|$)", help_text):
        return "lora", None
    if "--lora-paths" in help_text:
        return "lora-paths", None
    return "unavailable", "Esta versión de MFLUX no reconoce la opción de adaptadores LoRA."


def checkpoint_adapters(archive: zipfile.ZipFile) -> list[str]:
    """Lista los archivos *_adapter.safetensors que contiene un checkpoint ZIP."""
    try:
        manifest = json.loads(archive.read("checkpoint.json"))
        member = manifest["files"]["lora_adapter"]
        if member.endswith(".safetensors") and member in archive.namelist():
            return [member]
    except (KeyError, TypeError, AttributeError, ValueError):
        pass
    return [name for name in archive.namelist() if Path(name).name.endswith("_adapter.safetensors")]


def list_loras() -> list[dict[str, Any]]:
    """Lista los adaptadores LoRA disponibles en models/."""
    ensure_dirs()
    loras: list[dict[str, Any]] = []
    for path in sorted(MODELS_DIR.rglob("*.safetensors")):
        if not path.is_file():
            continue
        stat = path.stat()
        rel = path.relative_to(MODELS_DIR).as_posix()
        loras.append(
            {
                "name": path.stem,
                "filename": path.name,
                "relative_path": rel,
                "size_mb": round(stat.st_size / BYTES_PER_MB, 2),
                "modified_at": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
            }
        )
    return loras


def list_checkpoint_zips() -> list[dict[str, Any]]:
    """Lista los checkpoints ZIP de runs/ que contienen un adaptador, del más nuevo al más viejo."""
    if not RUNS_DIR.is_dir():
        return []
    found: list[dict[str, Any]] = []
    for zip_path in RUNS_DIR.rglob("*.zip"):
        try:
            stat = zip_path.stat()
            with zipfile.ZipFile(zip_path, "r") as zf:
                adapters = checkpoint_adapters(zf)
        except (OSError, zipfile.BadZipFile):
            continue
        if not adapters:
            continue
        found.append(
            {
                "relative_path": zip_path.relative_to(RUNS_DIR).as_posix(),
                "name": zip_path.name,
                "adapters": adapters,
                "size_mb": round(stat.st_size / BYTES_PER_MB, 2),
                "modified_at": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
            }
        )
    return sorted(found, key=lambda item: item["modified_at"], reverse=True)


def get_dataset_summary() -> dict[str, Any]:
    """Cuenta imágenes y captions del dataset y resume configs/train.json."""
    def count_split(folder: Path) -> tuple[int, int]:
        if not folder.is_dir():
            return 0, 0
        imgs = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        txts = [
            p
            for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() == ".txt" and not p.name.startswith("preview_")
        ]
        return len(imgs), len(txts)

    train_imgs, train_txts = count_split(TRAIN_DATA_DIR)
    val_imgs, val_txts = count_split(VAL_DATA_DIR)

    train_cfg: dict[str, Any] = {}
    if TRAIN_CONFIG_PATH.is_file():
        try:
            train_cfg = json.loads(TRAIN_CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            train_cfg = {}

    return {
        "train_images": train_imgs,
        "train_captions": train_txts,
        "validation_images": val_imgs,
        "validation_captions": val_txts,
        "trigger_token": TRIGGER_TOKEN,
        "train_config": {
            "model": train_cfg.get("model", BASE_MODEL_ID),
            "max_resolution": train_cfg.get("max_resolution"),
            "num_epochs": train_cfg.get("training_loop", {}).get("num_epochs"),
            "quantize": train_cfg.get("quantize"),
        },
    }


def parse_progress_from_line(line: str, total_steps: int) -> tuple[float | None, str | None]:
    """Traduce una línea de salida de MFLUX a (porcentaje, texto de progreso)."""
    lower = line.lower()
    if "download" in lower or "fetching" in lower:
        return None, "Descargando pesos del modelo..."
    if "lora" in lower:
        return None, "Aplicando adaptador LoRA..."
    if "saving" in lower or "saved" in lower:
        return PROGRESS_SAVING_PERCENT, "Guardando imagen..."
    step_match = re.search(r"\b(\d{1,3})\s*/\s*(\d{1,3})\b", line)
    if step_match:
        current = int(step_match.group(1))
        total = int(step_match.group(2))
        if total == total_steps and current <= total:
            pct = min(PROGRESS_MAX_PERCENT, round((current / total) * 100.0, 1))
            return pct, f"Paso {current} de {total}"
    return None, None


def run_generation_worker(job: GenerationJob, cmd: list[str], total_steps: int) -> None:
    """Ejecuta MFLUX en un hilo aparte, lee su salida y actualiza el estado del trabajo."""
    global _ACTIVE_JOB_ID
    job.started_at = time.monotonic()
    job.status = "running"
    job.progress_label = "Iniciando MFLUX y cargando FLUX.2 Klein..."

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        job.process = proc

        assert proc.stdout is not None
        with proc.stdout:
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                job.logs.append(line)
                if len(job.logs) > JOB_LOG_MAX_LINES:
                    job.logs = job.logs[-JOB_LOG_KEEP_LINES:]
                pct, label = parse_progress_from_line(line, total_steps)
                if label is not None:
                    job.progress = pct
                    job.progress_label = label

        return_code = proc.wait()
        job.finished_at = time.monotonic()
        output_path = GENERATIONS_DIR / job.output_filename

        if return_code == 0 and output_path.is_file() and output_path.stat().st_size > 0:
            job.metadata["elapsed_seconds"] = job.elapsed_seconds()
            job.metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
            meta_path = GENERATIONS_DIR / f"{job.job_id}.metadata.json"
            meta_path.write_text(json.dumps(job.metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            job.progress = 100.0
            job.progress_label = "Imagen generada."
            job.status = "completed"
        else:
            job.status = "failed"
            tail = " | ".join(job.logs[-JOB_ERROR_TAIL_LINES:]) if job.logs else f"Código de salida {return_code}"
            job.error = (
                "MFLUX terminó sin guardar una imagen. " + tail if return_code == 0
                else f"MFLUX terminó con error (código {return_code}): {tail}"
            )
            job.progress_label = "Error durante la generación."
    except Exception as exc:
        job.finished_at = time.monotonic()
        job.status = "failed"
        job.error = f"No se pudo ejecutar MFLUX: {exc}"
        job.progress_label = "Error interno."
    finally:
        job.process = None
        with _JOBS_LOCK:
            if _ACTIVE_JOB_ID == job.job_id:
                _ACTIVE_JOB_ID = None


class ChibiHandler(BaseHTTPRequestHandler):
    """Atiende la interfaz web y la API (/api/...) del Filtro Chibi."""

    server_version = "ChibiStudio/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        # Log compacto sin ruido de polling
        if args and isinstance(args[0], str) and "/api/jobs/" in args[0]:
            return
        sys.stderr.write(f"[ChibiStudio] {self.address_string()} - {format % args}\n")

    def send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, file_path: Path, cache_control: str = "no-cache") -> None:
        if not file_path.is_file():
            self.send_json({"error": "Archivo no encontrado."}, HTTPStatus.NOT_FOUND)
            return
        mime_type, _ = mimetypes.guess_type(str(file_path))
        if not mime_type:
            mime_type = "application/octet-stream"
        data = file_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache_control)
        self.end_headers()
        self.wfile.write(data)

    def read_json_body(self, max_bytes: int = MAX_GENERATION_BODY_BYTES) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if not raw_len:
            return {}
        content_len = int(raw_len)
        if content_len < 0:
            raise ValueError("Content-Length inválido.")
        if content_len > max_bytes:
            raise OverflowError("El archivo enviado excede el límite permitido.")
        raw = self.rfile.read(content_len)
        body = json.loads(raw.decode("utf-8"))
        if not isinstance(body, dict):
            raise ValueError("La solicitud debe ser un objeto JSON.")
        return body

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            self.send_file(STATIC_DIR / "index.html")
            return

        if path.startswith("/static/"):
            rel = path[len("/static/") :]
            target = (STATIC_DIR / rel).resolve()
            if not target.is_relative_to(STATIC_DIR.resolve()):
                self.send_json({"error": "Ruta no permitida."}, HTTPStatus.FORBIDDEN)
                return
            self.send_file(target)
            return

        if path.startswith("/files/uploads/"):
            name = Path(urllib.parse.unquote(path[len("/files/uploads/") :])).name
            target = (UPLOADS_DIR / name).resolve()
            if not target.is_relative_to(UPLOADS_DIR.resolve()):
                self.send_json({"error": "Ruta no permitida."}, HTTPStatus.FORBIDDEN)
                return
            self.send_file(target, cache_control=FILES_CACHE_CONTROL)
            return

        if path.startswith("/files/generations/"):
            name = Path(urllib.parse.unquote(path[len("/files/generations/") :])).name
            target = (GENERATIONS_DIR / name).resolve()
            if not target.is_relative_to(GENERATIONS_DIR.resolve()):
                self.send_json({"error": "Ruta no permitida."}, HTTPStatus.FORBIDDEN)
                return
            self.send_file(target, cache_control=FILES_CACHE_CONTROL)
            return

        if path == "/api/status":
            self.handle_status()
            return

        if path.startswith("/api/jobs/"):
            job_id = path[len("/api/jobs/") :].strip("/")
            with _JOBS_LOCK:
                job = _JOBS.get(job_id)
            if job is None:
                self.send_json({"error": "Trabajo no encontrado."}, HTTPStatus.NOT_FOUND)
                return
            self.send_json(job.to_dict())
            return

        self.send_json({"error": "Endpoint no encontrado."}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/generate":
            self.handle_generate()
            return

        if path == "/api/extract-checkpoint":
            self.handle_extract_checkpoint()
            return

        self.send_json({"error": "Endpoint no encontrado."}, HTTPStatus.NOT_FOUND)

    def handle_status(self) -> None:
        mflux_bin = find_mflux_edit_bin()
        flag_style, runtime_error = mflux_status(mflux_bin)
        loras = list_loras()
        checkpoints = list_checkpoint_zips()
        with _JOBS_LOCK:
            active = _JOBS[_ACTIVE_JOB_ID].to_dict() if _ACTIVE_JOB_ID and _ACTIVE_JOB_ID in _JOBS else None

        self.send_json(
            {
                "project_root": str(PROJECT_ROOT),
                "mflux_available": runtime_error is None,
                "mflux_error": runtime_error,
                "mflux_bin": str(mflux_bin) if mflux_bin else None,
                "lora_flag_style": flag_style,
                "setup_command": detect_python_setup_command(),
                "train_command": TRAIN_SCRIPT,
                "models": loras,
                "checkpoints": checkpoints,
                "base_models": ALLOWED_MODELS,
                "dataset": get_dataset_summary(),
                "active_job": active,
            }
        )

    def handle_extract_checkpoint(self) -> None:
        ensure_dirs()
        try:
            body = self.read_json_body(max_bytes=MAX_SMALL_JSON_BYTES)
        except Exception as exc:
            self.send_json({"error": f"JSON inválido: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        rel_zip = str(body.get("checkpoint_path", "")).strip()
        adapter_member = str(body.get("adapter_member", "")).strip()
        output_name = sanitize_filename(str(body.get("output_name", "")).strip(), fallback="")

        zip_path = (RUNS_DIR / rel_zip).resolve()
        if not rel_zip or not zip_path.is_relative_to(RUNS_DIR.resolve()) or not zip_path.is_file():
            self.send_json({"error": "Checkpoint ZIP no encontrado en runs/."}, HTTPStatus.NOT_FOUND)
            return

        temp_path = MODELS_DIR / f".{uuid.uuid4().hex}.tmp"
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                adapters = checkpoint_adapters(zf)
                if not adapters or (adapter_member and adapter_member not in adapters):
                    self.send_json({"error": "El checkpoint no contiene el adaptador LoRA solicitado."}, HTTPStatus.BAD_REQUEST)
                    return
                chosen = adapter_member if adapter_member in adapters else adapters[0]
                if not output_name:
                    output_name = sanitize_filename(Path(chosen).name, fallback="chibi_lora.safetensors")
                if not output_name.endswith(".safetensors"):
                    output_name += ".safetensors"
                dest = MODELS_DIR / output_name
                with zf.open(chosen, "r") as src, temp_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                temp_path.replace(dest)
        except Exception as exc:
            self.send_json({"error": f"No se pudo extraer la LoRA: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        finally:
            temp_path.unlink(missing_ok=True)

        self.send_json({"extracted": output_name, "models": list_loras()})

    def handle_generate(self) -> None:
        """Valida la petición, arma el comando de MFLUX y lanza la generación en segundo plano."""
        global _ACTIVE_JOB_ID
        ensure_dirs()

        mflux_bin = find_mflux_edit_bin()
        if mflux_bin is None:
            self.send_json(
                {
                    "error": (
                        "MFLUX aún no está instalado en .venv. Ejecuta primero el comando de "
                        f"instalación: {detect_python_setup_command()}"
                    ),
                    "code": "MFLUX_NOT_INSTALLED",
                    "setup_command": detect_python_setup_command(),
                },
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
            return
        flag_style, runtime_error = mflux_status(mflux_bin)
        if runtime_error:
            self.send_json({"error": runtime_error, "code": "MFLUX_UNAVAILABLE"}, HTTPStatus.SERVICE_UNAVAILABLE)
            return

        try:
            body = self.read_json_body()
        except OverflowError as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        except Exception as exc:
            self.send_json({"error": f"Solicitud JSON inválida: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        # 1. Resolver imagen de entrada (nueva o reutilizada)
        reused_input = str(body.get("input_filename", "")).strip()
        image_data_url = str(body.get("image_data", "")).strip()
        original_name = str(body.get("filename", DEFAULT_INPUT_FILENAME)).strip()

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        job_id = f"{timestamp}_{uuid.uuid4().hex[:8]}"

        if image_data_url:
            if "," in image_data_url and image_data_url.startswith("data:"):
                _, b64_part = image_data_url.split(",", 1)
            else:
                b64_part = image_data_url
            try:
                image_bytes = base64.b64decode(b64_part, validate=True)
            except Exception:
                self.send_json({"error": "No se pudo decodificar la imagen subida."}, HTTPStatus.BAD_REQUEST)
                return
            if len(image_bytes) > MAX_IMAGE_BYTES:
                self.send_json({"error": f"La imagen supera el límite de {MAX_IMAGE_MB} MB."}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                return
            ext, img_w, img_h = detect_image_format_and_size(image_bytes)
            if ext is None:
                self.send_json(
                    {"error": "Formato no soportado. Usa PNG, JPEG o WEBP."},
                    HTTPStatus.BAD_REQUEST,
                )
                return
            safe_stem = Path(sanitize_filename(original_name, fallback="input")).stem[:MAX_INPUT_NAME_CHARS]
            input_filename = f"{job_id}_{safe_stem}{ext}"
            input_path = UPLOADS_DIR / input_filename
        elif reused_input:
            safe_reused = Path(reused_input).name
            input_path = (UPLOADS_DIR / safe_reused).resolve()
            if not input_path.is_relative_to(UPLOADS_DIR.resolve()) or not input_path.is_file():
                self.send_json({"error": "La imagen previa ya no existe en disco."}, HTTPStatus.BAD_REQUEST)
                return
            input_filename = safe_reused
            _, img_w, img_h = detect_image_format_and_size(input_path.read_bytes())
        else:
            self.send_json({"error": "Debes subir una imagen de entrada."}, HTTPStatus.BAD_REQUEST)
            return

        # 2. Validar parámetros del modelo y LoRA
        model = str(body.get("model", DEFAULT_MODEL)).strip()
        if model not in ALLOWED_MODELS:
            self.send_json({"error": f"Modelo no permitido: {model}"}, HTTPStatus.BAD_REQUEST)
            return

        lora_rel = str(body.get("lora_path", "")).strip()
        lora_abs: Path | None = None
        if lora_rel:
            candidate = (MODELS_DIR / lora_rel).resolve()
            if (
                not candidate.is_relative_to(MODELS_DIR.resolve())
                or not candidate.is_file()
                or candidate.suffix.lower() != ".safetensors"
            ):
                self.send_json({"error": f"Adaptador LoRA no encontrado en models/: {lora_rel}"}, HTTPStatus.BAD_REQUEST)
                return
            lora_abs = candidate

        prompt = str(body.get("prompt", "")).strip()
        if not prompt:
            prompt = DEFAULT_PROMPT
        ensure_trigger = bool(body.get("ensure_trigger", True))
        if ensure_trigger and lora_abs is not None and TRIGGER_TOKEN.lower() not in prompt.lower():
            prompt = f"{TRIGGER_TOKEN}, {prompt}"

        try:
            model_defaults = ALLOWED_MODELS[model]
            lora_scale = clamp(float(body.get("lora_scale", DEFAULT_LORA_SCALE)), LORA_SCALE_MIN, LORA_SCALE_MAX)
            steps = clamp(int(body.get("steps", model_defaults["default_steps"])), STEPS_MIN, STEPS_MAX)
            guidance = clamp(float(body.get("guidance", model_defaults["default_guidance"])), GUIDANCE_MIN, GUIDANCE_MAX)
            max_size = int(body.get("max_size", DEFAULT_MAX_SIZE))
        except (TypeError, ValueError, OverflowError):
            self.send_json({"error": "Parámetros numéricos inválidos."}, HTTPStatus.BAD_REQUEST)
            return
        if model == DISTILLED_MODEL_ID:
            guidance = DISTILLED_MODEL_GUIDANCE

        quantize_raw = body.get("quantize", DEFAULT_QUANTIZE_BITS)
        quantize: int | None = None
        if quantize_raw not in (None, "", "none", 0, "0"):
            try:
                q_val = int(quantize_raw)
                if q_val not in ALLOWED_QUANTIZE_BITS:
                    raise ValueError()
                quantize = q_val
            except (TypeError, ValueError, OverflowError):
                self.send_json({"error": "Cuantización debe ser 8, 4 o vacía."}, HTTPStatus.BAD_REQUEST)
                return

        low_ram = bool(body.get("low_ram", DEFAULT_LOW_RAM))

        seed_raw = body.get("seed")
        if seed_raw in (None, ""):
            seed = random.randint(SEED_MIN, SEED_MAX)
        else:
            try:
                seed = int(seed_raw)
            except (TypeError, ValueError, OverflowError):
                self.send_json({"error": "La semilla debe ser un número entero."}, HTTPStatus.BAD_REQUEST)
                return

        target_w, target_h = compute_target_dimensions(img_w, img_h, max_size)
        output_filename = f"{job_id}.png"
        output_path = GENERATIONS_DIR / output_filename

        # 3. Construir comando mflux-generate-flux2-edit
        cmd: list[str] = [
            str(mflux_bin),
            "--model",
            model,
            "--image-paths",
            str(input_path),
            "--prompt",
            prompt,
            "--steps",
            str(steps),
            "--guidance",
            f"{guidance:.2f}",
            "--seed",
            str(seed),
            "--output",
            str(output_path),
        ]

        if quantize is not None:
            cmd.extend(["--quantize", str(quantize)])
        if low_ram:
            cmd.append("--low-ram")
        if target_w and target_h:
            cmd.extend(["--width", str(target_w), "--height", str(target_h)])

        if lora_abs is not None:
            if flag_style == "lora-paths":
                cmd.extend(["--lora-paths", str(lora_abs), "--lora-scales", f"{lora_scale:.2f}"])
            else:
                cmd.extend(["--lora", str(lora_abs), f"{lora_scale:.2f}"])

        metadata = {
            "id": job_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "input_filename": input_filename,
            "original_filename": original_name,
            "output_filename": output_filename,
            "input_size": [img_w, img_h] if img_w and img_h else None,
            "output_size": [target_w, target_h] if target_w and target_h else None,
            "model": model,
            "lora_path": lora_rel or None,
            "lora_scale": lora_scale if lora_abs is not None else None,
            "prompt": prompt,
            "steps": steps,
            "guidance": guidance,
            "quantize": quantize,
            "low_ram": low_ram,
            "seed": seed,
            "max_size": max_size,
        }

        job = GenerationJob(
            job_id=job_id,
            command=cmd,
            input_filename=input_filename,
            output_filename=output_filename,
            metadata=metadata,
        )

        with _JOBS_LOCK:
            active_job_id = _ACTIVE_JOB_ID
            if active_job_id is None:
                _JOBS[job_id] = job
                _ACTIVE_JOB_ID = job_id
        if active_job_id is not None:
            self.send_json(
                {
                    "error": "Ya hay una generación en curso. Espera a que termine.",
                    "active_job_id": active_job_id,
                },
                HTTPStatus.CONFLICT,
            )
            return

        if image_data_url:
            try:
                input_path.write_bytes(image_bytes)
            except OSError as exc:
                with _JOBS_LOCK:
                    del _JOBS[job_id]
                    _ACTIVE_JOB_ID = None
                self.send_json({"error": f"No se pudo guardar la imagen: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return

        worker = threading.Thread(
            target=run_generation_worker,
            args=(job, cmd, steps),
            daemon=True,
        )
        worker.start()

        self.send_json(job.to_dict(), HTTPStatus.ACCEPTED)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interfaz web local para FLUX.2 Klein + LoRA chibi.")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Dirección de escucha (por defecto: {DEFAULT_HOST}).")
    parser.add_argument("--port", type=int, help=f"Puerto HTTP. Si se omite, busca uno libre a partir de {FIRST_PORT}.")
    parser.add_argument("--open", action="store_true", help="Abre el navegador al iniciar.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_dirs()
    ports = (args.port,) if args.port is not None else range(FIRST_PORT, FIRST_PORT + PORT_SEARCH_COUNT)
    for port in ports:
        try:
            server = ThreadingHTTPServer((args.host, port), ChibiHandler)
            break
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                print(f"No se pudo iniciar el servidor: {exc}", file=sys.stderr)
                return 1
    else:
        print("Puerto ocupado. Indica otro con --port, por ejemplo --port 8780.", file=sys.stderr)
        return 1
    url = f"http://{args.host}:{server.server_port}"
    print(f"Filtro Chibi iniciado en {url}", flush=True)
    mflux_bin = find_mflux_edit_bin()
    if mflux_bin:
        print(f"MFLUX detectado: {mflux_bin}", flush=True)
    else:
        print(
            f"AVISO: MFLUX no detectado todavía. Instálalo con: {detect_python_setup_command()}",
            flush=True,
        )
    if args.open:
        threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nCerrando servidor...", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
