#!/usr/bin/env python3
"""Comprueba pares imagen/caption antes de pasarlos a MFLUX."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from PIL import Image

# =============================================================================
# === PARÁMETROS DE VALIDACIÓN ===
# =============================================================================
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}  # Formatos de imagen aceptados
CAPTION_EXTENSION = ".txt"           # Cada imagen necesita un caption con el mismo nombre
IGNORED_CAPTION_PREFIX = "preview_"  # Archivos de vista previa que no son captions
DEFAULT_DATASET_DIR = Path("data/train")
MIN_RECOMMENDED_SIDE_PX = 256        # Por debajo de esto se avisa de resolución baja
HASH_BLOCK_BYTES = 1024 * 1024       # Bloque de lectura al calcular el hash (1 MB)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Carpeta plana con imágenes y captions de mismo nombre (por defecto: data/train).",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    """Hash SHA-256 del archivo; sirve para detectar imágenes duplicadas."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(HASH_BLOCK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()

    if not root.is_dir():
        print(f"ERROR: no existe la carpeta: {root}")
        return 1

    images = sorted(
        path for path in root.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    captions = {
        path.stem: path
        for path in root.iterdir()
        if path.is_file()
        and path.suffix.lower() == CAPTION_EXTENSION
        and not path.name.startswith(IGNORED_CAPTION_PREFIX)
    }

    errors: list[str] = []
    warnings: list[str] = []
    image_stems = {image.stem for image in images}
    seen_hashes: dict[str, Path] = {}

    if not images:
        errors.append("No se encontraron imágenes en la carpeta.")

    for image_path in images:
        caption_path = captions.get(image_path.stem)
        if caption_path is None:
            errors.append(f"Falta caption para {image_path.name} (se esperaba {image_path.stem}.txt).")
        else:
            try:
                caption = caption_path.read_text(encoding="utf-8").strip()
            except UnicodeDecodeError:
                errors.append(f"El caption no es UTF-8: {caption_path.name}.")
                caption = ""
            if not caption:
                errors.append(f"El caption está vacío: {caption_path.name}.")
            elif "\n" in caption or "\r" in caption:
                errors.append(f"El caption debe ocupar una sola línea: {caption_path.name}.")

        try:
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                width, height = image.size
            if min(width, height) < MIN_RECOMMENDED_SIDE_PX:
                warnings.append(f"Resolución baja ({width}x{height}): {image_path.name}.")
        except Exception as exc:  # Pillow exposes several decoder-specific exceptions.
            errors.append(f"No se pudo leer {image_path.name}: {exc}.")
            continue

        digest = sha256(image_path)
        if digest in seen_hashes:
            warnings.append(
                f"Posible duplicado exacto: {image_path.name} y {seen_hashes[digest].name}."
            )
        else:
            seen_hashes[digest] = image_path

    for stem, caption_path in captions.items():
        if stem not in image_stems:
            errors.append(f"Caption sin imagen correspondiente: {caption_path.name}.")

    print(f"Carpeta: {root}")
    print(f"Imágenes: {len(images)}")
    print(f"Captions: {len(captions)}")
    for warning in warnings:
        print(f"AVISO: {warning}")
    for error in errors:
        print(f"ERROR: {error}")

    if errors:
        print("Resultado: faltan correcciones antes de entrenar.")
        return 1

    print("Resultado: pares y archivos legibles.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
