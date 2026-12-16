"""Prepara las imágenes de DisasterView para entrenar rápido.

Lee las imágenes RAW (1080p), las reduce a 144x256 (misma proporción 16:9) y las guarda en
cache/{train,val,test}.npz junto con su etiqueta y el video de origen.

El conjunto de cada imagen viene de split_manifest.json (split OFICIAL por video): todos los
frames de un mismo video caen en el mismo conjunto. Así se evita la fuga de datos que habría
si frames casi idénticos de un video quedaran unos en train y otros en test.

Uso:  .venv311/bin/python src/preparar_datos.py
"""
from __future__ import annotations
import json, os
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT.parent / "Dataset" / "datasets" / "disasterview"
RAW = DATASET / "disasterview-raw" / "images"
CACHE = ROOT / "cache"
CLASSES = ["earthquake", "flood", "tornado", "wildfire"]
SIZE = (256, 144)  # ancho, alto


def leer(job):
    _, cls, vid, path = job
    im = Image.open(path)
    im.draft("RGB", (SIZE[0] * 2, SIZE[1] * 2))  # decodifica JPEG a menor resolución: mucho más rápido
    return np.asarray(im.convert("RGB").resize(SIZE, Image.BILINEAR))


def main():
    manifest = json.loads((DATASET / "split_manifest.json").read_text())
    split_de = {k.replace(".info", ""): v["split"] for k, v in manifest["videos"].items()}
    jobs = []
    for cls in CLASSES:
        for vid in sorted(p.name for p in (RAW / cls).iterdir() if p.is_dir()):
            split = split_de.get(f"{cls}/{vid}")
            if split is None:
                print("Video sin split en el manifest, se omite:", cls, vid)
                continue
            for f in sorted((RAW / cls / vid).glob("*.jpg")):
                jobs.append((split, cls, vid, str(f)))
    CACHE.mkdir(exist_ok=True)
    for split in ("train", "val", "test"):
        sel = [j for j in jobs if j[0] == split]
        with Pool() as pool:
            X = np.stack(pool.map(leer, sel, chunksize=64))
        y = np.array([CLASSES.index(j[1]) for j in sel], np.int32)
        vid = np.array([f"{j[1]}/{j[2]}" for j in sel])
        np.savez(CACHE / f"{split}.npz", X=X, y=y, vid=vid)
        print(f"{split}: {X.shape[0]} imágenes, {len(set(vid))} videos, por clase {np.bincount(y, minlength=4)}")


if __name__ == "__main__":
    main()
