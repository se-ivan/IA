#!/usr/bin/env python3
"""Descarga y prepara el dataset chibi de licencia libre en data/train y data/validation."""

from __future__ import annotations

import argparse
import io
import json
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

# =============================================================================
# === RUTAS DEL PROYECTO ===
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "chibi_libres"     # Copia de cada descarga sin procesar
TRAIN_DIR = DATA_DIR / "train"                  # Imágenes + captions para entrenar
VAL_DIR = DATA_DIR / "validation"               # Imágenes + captions de validación
VALIDATOR_SCRIPT = PROJECT_ROOT / "scripts" / "validate_dataset.py"

# =============================================================================
# === PROCESAMIENTO DE IMÁGENES ===
# =============================================================================
MAX_SIDE = 1024                     # Lado más largo de cada imagen guardada (px)
WHITE_BACKGROUND = (255, 255, 255, 255)  # Fondo para imágenes con transparencia
TRIM_WHITE_THRESHOLD = 248          # Píxel "blanco" al recortar bordes (0-255)
PANEL_WHITE_THRESHOLD = 245         # Píxel "blanco" al buscar la barra entre paneles
PANEL_SEARCH_START = 0.40           # La barra se busca entre el 40 %...
PANEL_SEARCH_END = 0.60             # ...y el 60 % del ancho
PANEL_SAMPLE_ROWS = 120             # Filas muestreadas por columna al buscar la barra
OPENCLIPART_WIDTH_PX = 800          # Tamaño que se pide a Openclipart

# =============================================================================
# === DESCARGAS (red) ===
# =============================================================================
USER_AGENT = (
    "Proyecto04ChibiLoRA/1.0 "
    "(https://commons.wikimedia.org/; educational FLUX.2 Klein LoRA dataset)"
)
ACCEPT_HEADER = "image/png,image/jpeg,image/webp,image/*,*/*;q=0.8"
DOWNLOAD_TIMEOUT_SECONDS = 45       # Tiempo máximo por descarga
DOWNLOAD_RETRIES = 4                # Intentos por URL
RETRY_BASE_DELAY_SECONDS = 2.0      # Espera entre intentos: 2 s, 4 s, 8 s...
RETRY_MAX_DELAY_SECONDS = 20.0      # Espera máxima si el servidor pide "Retry-After"
RETRYABLE_HTTP_CODES = (429, 500, 502, 503, 504)  # Errores temporales que se reintentan
PAUSE_AFTER_WIKIMEDIA_SECONDS = 1.2 # Pausa entre descargas para respetar límites de tasa
PAUSE_AFTER_OPENCLIPART_SECONDS = 0.4


@dataclass(frozen=True)
class AssetSpec:
    local_rel: str
    source_kind: str  # "wikimedia" | "openclipart"
    primary_url: str
    commons_title: str | None = None
    openclipart_id: int | None = None
    crop_panel: str | None = None  # None | "left" | "right"


ASSETS: tuple[AssetSpec, ...] = (
    # --- Wikimedia Commons (CC0 1.0 / CC BY 4.0 / BSD-3 / CC BY-SA) ---
    AssetSpec(
        local_rel="train/chibi_001.png",
        source_kind="wikimedia",
        primary_url="https://upload.wikimedia.org/wikipedia/commons/3/30/Thinkchan.png",
        commons_title="File:Thinkchan.png",
    ),
    AssetSpec(
        local_rel="train/chibi_002.png",
        source_kind="wikimedia",
        primary_url="https://upload.wikimedia.org/wikipedia/commons/f/fa/Chibi_st_francis.png",
        commons_title="File:Chibi_st_francis.png",
    ),
    AssetSpec(
        local_rel="train/chibi_003.png",
        source_kind="wikimedia",
        primary_url="https://thumb.wikimedia.org/wikipedia/commons/thumb/e/e6/Woman_knight_warrior_in_armor%2C_holding_a_sword.svg/960px-Woman_knight_warrior_in_armor%2C_holding_a_sword.svg.png",
        commons_title="File:Woman_knight_warrior_in_armor,_holding_a_sword.svg",
    ),
    AssetSpec(
        local_rel="train/chibi_004.png",
        source_kind="wikimedia",
        primary_url="https://thumb.wikimedia.org/wikipedia/commons/thumb/5/58/Cute_girl.svg/960px-Cute_girl.svg.png",
        commons_title="File:Cute_girl.svg",
    ),
    AssetSpec(
        local_rel="train/chibi_005.png",
        source_kind="wikimedia",
        primary_url="https://thumb.wikimedia.org/wikipedia/commons/thumb/a/ac/Kemonomimi_neko.svg/960px-Kemonomimi_neko.svg.png",
        commons_title="File:Kemonomimi_neko.svg",
    ),
    AssetSpec(
        local_rel="train/chibi_006.png",
        source_kind="wikimedia",
        primary_url="https://thumb.wikimedia.org/wikipedia/commons/thumb/5/55/Chibi_wikipetan_wikiproyecto_pintada_con_pluma_sin_texto.svg/960px-Chibi_wikipetan_wikiproyecto_pintada_con_pluma_sin_texto.svg.png",
        commons_title="File:Chibi_wikipetan_wikiproyecto_pintada_con_pluma_sin_texto.svg",
    ),
    AssetSpec(
        local_rel="train/chibi_007.png",
        source_kind="wikimedia",
        primary_url="https://upload.wikimedia.org/wikipedia/commons/8/8b/Example_L2D_models.jpg",
        commons_title="File:Example_L2D_models.jpg",
    ),
    AssetSpec(
        local_rel="train/chibi_008.png",
        source_kind="wikimedia",
        primary_url="https://upload.wikimedia.org/wikipedia/commons/0/03/Contoh_Sebuah_gambar_bergaya_chibi.png",
        commons_title="File:Contoh_Sebuah_gambar_bergaya_chibi.png",
    ),
    AssetSpec(
        local_rel="train/chibi_009.png",
        source_kind="wikimedia",
        primary_url="https://upload.wikimedia.org/wikipedia/commons/4/46/Renderchan.png",
        commons_title="File:Renderchan.png",
    ),
    AssetSpec(
        local_rel="train/chibi_010.png",
        source_kind="wikimedia",
        primary_url="https://upload.wikimedia.org/wikipedia/commons/9/9a/Kiki_the_cyber_squirrel_mascot_of_krita_3.png",
        commons_title="File:Kiki_the_cyber_squirrel_mascot_of_krita_3.png",
    ),
    AssetSpec(
        local_rel="train/chibi_011.png",
        source_kind="wikimedia",
        primary_url="https://upload.wikimedia.org/wikipedia/commons/9/96/KDE_mascot_Konqi_for_graphics_applications.png",
        commons_title="File:KDE_mascot_Konqi_for_graphics_applications.png",
    ),
    AssetSpec(
        local_rel="train/chibi_012.png",
        source_kind="wikimedia",
        primary_url="https://upload.wikimedia.org/wikipedia/commons/1/17/%E8%AA%95%E7%94%9F%E6%97%A5%E3%81%AF%E8%89%AF%E3%81%84%E8%82%89%E3%81%A9%E3%81%93%E3%81%AE%E8%82%89.png",
        commons_title="File:誕生日は良い肉どこの肉.png",
    ),
    AssetSpec(
        local_rel="train/chibi_013.png",
        source_kind="wikimedia",
        primary_url="https://thumb.wikimedia.org/wikipedia/commons/thumb/6/6b/Kemonomimi_girl_in_chibi_style.svg/960px-Kemonomimi_girl_in_chibi_style.svg.png",
        commons_title="File:Kemonomimi_girl_in_chibi_style.svg",
    ),
    # --- Openclipart (CC0 1.0 Public Domain) ---
    AssetSpec(
        local_rel="train/chibi_014.png",
        source_kind="openclipart",
        primary_url="https://openclipart.org/image/800px/184899",
        openclipart_id=184899,
    ),
    AssetSpec(
        local_rel="train/chibi_015.png",
        source_kind="openclipart",
        primary_url="https://openclipart.org/image/800px/271757",
        openclipart_id=271757,
        crop_panel="left",
    ),
    AssetSpec(
        local_rel="train/chibi_016.png",
        source_kind="openclipart",
        primary_url="https://openclipart.org/image/800px/271899",
        openclipart_id=271899,
        crop_panel="right",
    ),
    AssetSpec(
        local_rel="train/chibi_017.png",
        source_kind="openclipart",
        primary_url="https://openclipart.org/image/800px/19835",
        openclipart_id=19835,
    ),
    AssetSpec(
        local_rel="train/chibi_018.png",
        source_kind="openclipart",
        primary_url="https://openclipart.org/image/800px/19791",
        openclipart_id=19791,
    ),
    AssetSpec(
        local_rel="train/chibi_019.png",
        source_kind="openclipart",
        primary_url="https://openclipart.org/image/800px/19874",
        openclipart_id=19874,
    ),
    AssetSpec(
        local_rel="train/chibi_020.png",
        source_kind="openclipart",
        primary_url="https://openclipart.org/image/800px/97597",
        openclipart_id=97597,
    ),
    AssetSpec(
        local_rel="train/chibi_021.png",
        source_kind="openclipart",
        primary_url="https://openclipart.org/image/800px/331783",
        openclipart_id=331783,
    ),
    AssetSpec(
        local_rel="train/chibi_022.png",
        source_kind="openclipart",
        primary_url="https://openclipart.org/image/800px/351293",
        openclipart_id=351293,
    ),
    # --- Validation (2 images) ---
    AssetSpec(
        local_rel="validation/chibi_val_001.png",
        source_kind="wikimedia",
        primary_url="https://upload.wikimedia.org/wikipedia/commons/0/0b/Teawie.png",
        commons_title="File:Teawie.png",
    ),
    AssetSpec(
        local_rel="validation/chibi_val_002.png",
        source_kind="openclipart",
        primary_url="https://openclipart.org/image/800px/189923",
        openclipart_id=189923,
    ),
)


def make_ssl_context() -> ssl.SSLContext:
    try:
        import certifi  # type: ignore

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


SSL_CTX = make_ssl_context()


def http_get_bytes(
    url: str, retries: int = DOWNLOAD_RETRIES, base_delay: float = RETRY_BASE_DELAY_SECONDS
) -> bytes:
    """Descarga una URL con reintentos y espera exponencial ante errores temporales."""
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": ACCEPT_HEADER,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT_SECONDS, context=SSL_CTX) as resp:
                data = resp.read()
                if not data:
                    raise RuntimeError("Respuesta vacía")
                return data
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in RETRYABLE_HTTP_CODES and attempt + 1 < retries:
                retry_after = exc.headers.get("Retry-After")
                wait = float(retry_after) if (retry_after and retry_after.isdigit()) else base_delay * (2**attempt)
                time.sleep(min(wait, RETRY_MAX_DELAY_SECONDS))
                continue
            raise
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(base_delay * (2**attempt))
                continue
            raise
    assert last_err is not None
    raise last_err


def resolve_wikimedia_urls(commons_title: str, width: int = MAX_SIDE) -> list[str]:
    """Pide a la API de Wikimedia Commons las URLs (miniatura y original) de un archivo."""
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "titles": commons_title,
            "prop": "imageinfo",
            "iiprop": "url",
            "iiurlwidth": str(width),
            "format": "json",
        }
    )
    api_url = f"https://commons.wikimedia.org/w/api.php?{params}"
    raw = http_get_bytes(api_url)
    payload = json.loads(raw.decode("utf-8"))
    pages = payload.get("query", {}).get("pages", {})
    urls: list[str] = []
    for page in pages.values():
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        thumb = info.get("thumburl")
        orig = info.get("url")
        if thumb:
            urls.append(thumb)
        if orig and not orig.lower().endswith(".svg") and orig not in urls:
            urls.append(orig)
    return urls


def candidate_urls(spec: AssetSpec) -> list[str]:
    """URLs a probar, en orden, para descargar una imagen del dataset."""
    urls: list[str] = []
    if spec.source_kind == "wikimedia" and spec.commons_title:
        try:
            urls.extend(resolve_wikimedia_urls(spec.commons_title, width=MAX_SIDE))
        except Exception as exc:
            print(f"  [aviso] API Wikimedia falló para {spec.commons_title}: {exc}", flush=True)
        if spec.primary_url not in urls:
            urls.append(spec.primary_url)
        if "thumb.wikimedia.org" in spec.primary_url:
            alt = spec.primary_url.replace("thumb.wikimedia.org", "upload.wikimedia.org")
            if alt not in urls:
                urls.append(alt)
    elif spec.source_kind == "openclipart" and spec.openclipart_id is not None:
        base = f"https://openclipart.org/image/{OPENCLIPART_WIDTH_PX}px/{spec.openclipart_id}"
        urls.append(base)
        urls.append(f"{base}?disposition=attachment")
    else:
        urls.append(spec.primary_url)
    return urls


def to_white_rgb(img: Image.Image) -> Image.Image:
    """Convierte a RGB poniendo un fondo blanco detrás de las zonas transparentes."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, WHITE_BACKGROUND)
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return img.convert("RGB")


def trim_white_border(rgb: Image.Image, threshold: int = TRIM_WHITE_THRESHOLD) -> Image.Image:
    """Recorta el margen blanco alrededor del dibujo."""
    w, h = rgb.size
    px = rgb.load()
    left, top, right, bottom = w, h, 0, 0
    for y in range(h):
        for x in range(w):
            r, g, b = px[x, y]
            if r < threshold or g < threshold or b < threshold:
                if x < left:
                    left = x
                if x > right:
                    right = x
                if y < top:
                    top = y
                if y > bottom:
                    bottom = y
    if right <= left or bottom <= top:
        return rgb
    return rgb.crop((left, top, right + 1, bottom + 1))


def crop_split_panel(rgb: Image.Image, side: str) -> Image.Image:
    """Extrae el panel izquierdo o derecho de una ilustración de 2 paneles separados por barra blanca."""
    w, h = rgb.size
    px = rgb.load()
    start_x = int(w * PANEL_SEARCH_START)
    end_x = int(w * PANEL_SEARCH_END)
    best_x = w // 2
    best_score = -1
    for x in range(start_x, end_x):
        white_count = 0
        for y in range(0, h, max(1, h // PANEL_SAMPLE_ROWS)):
            r, g, b = px[x, y]
            if r >= PANEL_WHITE_THRESHOLD and g >= PANEL_WHITE_THRESHOLD and b >= PANEL_WHITE_THRESHOLD:
                white_count += 1
        if white_count > best_score:
            best_score = white_count
            best_x = x
    half = rgb.crop((0, 0, best_x, h)) if side == "left" else rgb.crop((best_x, 0, w, h))
    return trim_white_border(half)


def process_and_save(raw_bytes: bytes, dest_path: Path, crop_panel: str | None) -> tuple[int, int]:
    """Fondo blanco, recorte de panel opcional, reducción a MAX_SIDE y guardado en PNG."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img.load()
        rgb = to_white_rgb(img)
    if crop_panel in ("left", "right"):
        rgb = crop_split_panel(rgb, crop_panel)
    if max(rgb.size) > MAX_SIDE:
        rgb.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    rgb.save(dest_path, format="PNG", optimize=True)
    return rgb.size


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Vuelve a descargar todas las imágenes aunque ya existan.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    VAL_DIR.mkdir(parents=True, exist_ok=True)

    failures: list[str] = []
    for idx, spec in enumerate(ASSETS, start=1):
        dest_path = DATA_DIR / spec.local_rel
        if dest_path.is_file() and not args.force:
            try:
                with Image.open(dest_path) as existing:
                    existing.verify()
                print(f"[{idx:02d}/{len(ASSETS)}] Ya existe: {spec.local_rel}", flush=True)
                continue
            except Exception:
                pass

        print(f"[{idx:02d}/{len(ASSETS)}] Descargando {spec.local_rel} ({spec.source_kind})...", flush=True)
        raw_bytes: bytes | None = None
        last_error: str = ""
        for url in candidate_urls(spec):
            try:
                data = http_get_bytes(url)
                with Image.open(io.BytesIO(data)) as probe:
                    probe.verify()
                raw_bytes = data
                break
            except Exception as exc:
                last_error = f"{url} -> {exc}"
                continue

        if raw_bytes is None:
            print(f"  ERROR en {spec.local_rel}: {last_error}", file=sys.stderr, flush=True)
            failures.append(f"{spec.local_rel}: {last_error}")
            continue

        raw_save = RAW_DIR / f"{dest_path.stem}_raw.bin"
        raw_save.write_bytes(raw_bytes)
        w, h = process_and_save(raw_bytes, dest_path, spec.crop_panel)
        print(f"  Guardada: {spec.local_rel} ({w}x{h})", flush=True)

        # Pausa respetuosa para evitar límites de tasa en Wikimedia Commons / Openclipart.
        time.sleep(PAUSE_AFTER_WIKIMEDIA_SECONDS if spec.source_kind == "wikimedia" else PAUSE_AFTER_OPENCLIPART_SECONDS)

    if failures:
        print("\nFallaron algunas descargas:", file=sys.stderr)
        for item in failures:
            print(f" - {item}", file=sys.stderr)
        return 1

    print("\nValidando datasets con scripts/validate_dataset.py...", flush=True)
    for split_dir in (TRAIN_DIR, VAL_DIR):
        proc = subprocess.run([sys.executable, str(VALIDATOR_SCRIPT), "--root", str(split_dir)], check=False)
        if proc.returncode != 0:
            return proc.returncode

    print("\nDataset chibi listo para entrenar con ./scripts/run_train.sh.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
