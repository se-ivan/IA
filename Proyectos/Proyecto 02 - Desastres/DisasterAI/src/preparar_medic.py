"""Convierte MEDIC (fotos de desastres de redes sociales, nivel de calle) a cache/medic_{train,val,test}.npz.

MEDIC: Alam et al. 2023, https://crisisnlp.qcri.org/medic/  (copia: https://doi.org/10.57945/manara.27852075)
Licencia CC BY-NC-SA 4.0 (solo uso no comercial; citar el artículo).
Descomprime MEDIC.tar.gz en  Proyecto 2/Dataset/MEDIC/  (debe quedar MEDIC_train.tsv ahí).

- Se usa la tarea "disaster_types" y el split oficial (train / dev / test) del dataset.
- Mapeo a las 6 clases del proyecto:
    earthquake -> 0 terremoto, flood -> 1 inundación, hurricane -> 2 tornado/huracán,
    fire -> 3 incendio, landslide -> 4 deslave, not_disaster -> 5 sin desastre.
  'other_disaster' se descarta (mezcla de cosas que no son ninguna de nuestras clases).
- Para no saturar la memoria y no desbalancear, se toma como máximo --max-train fotos por clase en train
  (sin_desastre y terremoto tienen muchas más) y --max-eval de sin_desastre en dev/test.
- Cada foto se recorta al centro a 16:9 y se reduce a 144x256, como los frames de video.

Uso:  .venv311/bin/python src/preparar_medic.py [--medic ruta/a/MEDIC]
"""
from __future__ import annotations
import argparse, csv, random
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MAPA = {"earthquake": 0, "flood": 1, "hurricane": 2, "fire": 3, "landslide": 4, "not_disaster": 5}

ap = argparse.ArgumentParser()
ap.add_argument("--medic", default=str(ROOT.parent / "Dataset" / "MEDIC"))
ap.add_argument("--salida", default=str(ROOT / "cache"))
ap.add_argument("--max-train", type=int, default=5000)
ap.add_argument("--max-eval", type=int, default=1500, help="máximo de 'sin desastre' en dev y test")
args = ap.parse_args()
SRC = Path(args.medic)


def leer(ruta):
    try:
        im = Image.open(SRC / ruta)
        im.draft("RGB", (512, 288))
        im = im.convert("RGB"); w, h = im.size
        if w / h > 16 / 9:
            nw = int(h * 16 / 9); im = im.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
        else:
            nh = int(w * 9 / 16); im = im.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
        return np.asarray(im.resize((256, 144), Image.BILINEAR))
    except Exception:
        return None


def main():
    salida = Path(args.salida); salida.mkdir(parents=True, exist_ok=True)
    vistos = set()
    for split, nombre in (("train", "train"), ("dev", "val"), ("test", "test")):
        filas = [r for r in csv.DictReader(open(SRC / f"MEDIC_{split}.tsv"), delimiter="\t") if r["disaster_types"] in MAPA]
        rng = random.Random(42)
        por_clase = {}
        for r in filas:
            por_clase.setdefault(r["disaster_types"], []).append(r)
        sel = []
        for c, rs in sorted(por_clase.items()):
            rng.shuffle(rs)
            tope = args.max_train if split == "train" else (args.max_eval if c == "not_disaster" else len(rs))
            sel += rs[:tope]
        rutas = [r["image_path"] for r in sel]
        assert not vistos & set(rutas), "la misma foto aparece en dos splits"
        vistos |= set(rutas)
        with Pool() as pool:
            imgs = pool.map(leer, rutas, chunksize=64)
        ok = [i for i, im in enumerate(imgs) if im is not None]
        X = np.stack([imgs[i] for i in ok])
        y = np.array([MAPA[sel[i]["disaster_types"]] for i in ok], np.int32)
        vid = np.array(["medic/" + rutas[i] for i in ok])
        np.savez(salida / f"medic_{nombre}.npz", X=X, y=y, vid=vid)
        print(f"{nombre}: {len(y)} fotos (fallaron {len(rutas) - len(ok)}), por clase {np.bincount(y, minlength=6)}", flush=True)


if __name__ == "__main__":
    main()
