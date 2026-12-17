"""Prepara las imágenes de DisasterView (dron) para entrenar rápido.

Lee las imágenes RAW (1080p), las reduce a 144x256 (misma proporción 16:9) y las guarda en
cache/{train,val,test}.npz junto con su etiqueta y el video de origen.

El conjunto de cada imagen viene de split_manifest.json (split OFICIAL por video): todos los
frames de un mismo video caen en el mismo conjunto. Así se evita la fuga de datos que habría
si frames casi idénticos de un video quedaran unos en train y otros en test.

Uso:  .venv311/bin/python src/preparar_datos.py
"""
from __future__ import annotations

import json
from multiprocessing import Pool

import numpy as np
from PIL import Image

from comun import ALTO_CACHE, ANCHO_CACHE, CARPETA_CACHE, CARPETA_DATASETS, CLASES_4

# =====================================================================================================
# 1. CONFIGURACIÓN
# =====================================================================================================
CARPETA_DISASTERVIEW = CARPETA_DATASETS / "datasets" / "disasterview"
CARPETA_IMAGENES = CARPETA_DISASTERVIEW / "disasterview-raw" / "images"   # images/<clase>/<video>/*.jpg
MANIFIESTO = CARPETA_DISASTERVIEW / "split_manifest.json"                  # split oficial por video
CLASES = CLASES_4
CONJUNTOS = ("train", "val", "test")
IMAGENES_POR_TAREA = 64       # imágenes que recibe cada proceso a la vez al leer en paralelo


# =====================================================================================================
# 2. LECTURA DE UNA IMAGEN
# =====================================================================================================
def leer_imagen(tarea) -> np.ndarray:
    """tarea = (conjunto, clase, video, ruta). Devuelve la imagen 144x256 RGB."""
    _, _, _, ruta = tarea
    imagen = Image.open(ruta)
    # Decodifica el JPEG directamente a una resolución menor (al doble del tamaño final): mucho más rápido.
    imagen.draft("RGB", (ANCHO_CACHE * 2, ALTO_CACHE * 2))
    return np.asarray(imagen.convert("RGB").resize((ANCHO_CACHE, ALTO_CACHE), Image.BILINEAR))


# =====================================================================================================
# 3. LISTA DE IMÁGENES Y GUARDADO POR CONJUNTO
# =====================================================================================================
def main():
    manifiesto = json.loads(MANIFIESTO.read_text())
    conjunto_de_video = {clave.replace(".info", ""): datos["split"] for clave, datos in manifiesto["videos"].items()}

    tareas = []
    for clase in CLASES:
        for video in sorted(p.name for p in (CARPETA_IMAGENES / clase).iterdir() if p.is_dir()):
            conjunto = conjunto_de_video.get(f"{clase}/{video}")
            if conjunto is None:
                print("Video sin split en el manifest, se omite:", clase, video)
                continue
            for archivo in sorted((CARPETA_IMAGENES / clase / video).glob("*.jpg")):
                tareas.append((conjunto, clase, video, str(archivo)))

    CARPETA_CACHE.mkdir(exist_ok=True)
    for conjunto in CONJUNTOS:
        seleccion = [t for t in tareas if t[0] == conjunto]
        with Pool() as procesos:
            X = np.stack(procesos.map(leer_imagen, seleccion, chunksize=IMAGENES_POR_TAREA))
        y = np.array([CLASES.index(t[1]) for t in seleccion], np.int32)
        videos = np.array([f"{t[1]}/{t[2]}" for t in seleccion])
        np.savez(CARPETA_CACHE / f"{conjunto}.npz", X=X, y=y, vid=videos)
        print(f"{conjunto}: {X.shape[0]} imágenes, {len(set(videos))} videos, "
              f"por clase {np.bincount(y, minlength=len(CLASES))}")


if __name__ == "__main__":
    main()
