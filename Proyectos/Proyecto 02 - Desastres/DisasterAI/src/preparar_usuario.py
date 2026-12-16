"""Prepara el dataset propio (dataset/<clase>/*.jpg) en cache/usuario_{train,val,test}.npz.

Clases del zip: incendio, inundacion, terremoto, tornado, tsunami -> índices del modelo de 7 clases:
  terremoto 0 | inundación 1 | tornado/huracán 2 | incendio 3 | (deslave 4) | (sin desastre 5) | tsunami 6

Reglas contra la fuga de datos:
  1. Las imágenes "revision_*" son frames del video de prueba (sin nombre.mp4). NO se usan para entrenar:
     ese video sigue siendo la prueba final. Se guardan aparte en cache/usuario_video.npz solo como referencia.
  2. Se agrupan las imágenes que vienen del mismo video o de la misma serie (tornado7_*, tohoku_116832_*, 10_203...),
     y también las casi copias (similitud >= 0.95). Cada grupo cae completo en un solo conjunto.
  3. Se quitan las imágenes que son casi copia de alguna imagen de val/test de DisasterView o de MEDIC
     (si están los cache/*.npz), para que esas pruebas sigan limpias.

Uso:  .venv311/bin/python src/preparar_usuario.py --dataset "ruta/a/dataset"
"""
from __future__ import annotations
import argparse, re
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MAPA = {"terremoto": 0, "inundacion": 1, "tornado": 2, "incendio": 3, "tsunami": 6}

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default=str(ROOT.parent / "Dataset" / "dataset"))
ap.add_argument("--cache", default=str(ROOT / "cache"))
ap.add_argument("--frac-val", type=float, default=0.15)
ap.add_argument("--frac-test", type=float, default=0.15)
ap.add_argument("--semilla", type=int, default=42)
args = ap.parse_args()
CACHE = Path(args.cache)


def a_16x9(im: Image.Image) -> np.ndarray:
    w, h = im.size
    if w / h > 16 / 9:
        nw = int(h * 16 / 9); im = im.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    else:
        nh = int(w * 9 / 16); im = im.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    return np.asarray(im.resize((256, 144), Image.BILINEAR))


def huella(a: np.ndarray) -> np.ndarray:
    """Miniatura 32x24 normalizada: dos imágenes casi iguales tienen producto punto cercano a 1."""
    x = np.asarray(Image.fromarray(a).resize((32, 24), Image.BILINEAR), np.float32).flatten()
    x -= x.mean()
    return x / (np.linalg.norm(x) + 1e-6)


def grupo_por_nombre(clase: str, nombre: str) -> str | None:
    base = nombre.rsplit(".", 1)[0]
    for patron in (r"^(tohoku_\d+)_", r"^(tornado\d+)_", r"^(sismo_q\d)_", r"^(japon)_", r"^(vista)_",
                   r"^(b46d01)-", r"^(\d+)_\d+$"):
        m = re.match(patron, base)
        if m:
            return f"{clase}/{m.group(1)}"
    return None  # imagen suelta (ndi_*, *_train, extra_*): se agrupa solo por similitud


def main():
    rutas, clases, X, completas = [], [], [], []
    for d in sorted(Path(args.dataset).iterdir()):
        if d.is_dir() and d.name in MAPA:
            for f in sorted(d.glob("*.jpg")):
                rutas.append(f"{d.name}/{f.name}"); clases.append(MAPA[d.name])
                im = Image.open(f).convert("RGB")
                X.append(a_16x9(im)); completas.append(np.asarray(im.resize((256, 144), Image.BILINEAR)))
    X = np.stack(X); y = np.array(clases, np.int32); rutas = np.array(rutas)
    es_video = np.array(["/revision_" in r for r in rutas])
    print(f"{len(y)} imágenes; {es_video.sum()} son frames del video de prueba (revision_*)")
    np.savez(CACHE / "usuario_video.npz", X=X[es_video], y=y[es_video], vid=rutas[es_video])

    H = np.stack([huella(a) for a in X])
    # La comparación se hace con el recorte 16:9 y con la imagen completa (otros datasets pudieron recortar distinto).
    H2 = np.stack([huella(a) for a in completas]); del completas
    # 3. casi copias de val/test de otros datasets
    quitar = np.zeros(len(y), bool)
    for arch in ("val.npz", "test.npz", "medic_val.npz", "medic_test.npz"):
        p = CACHE / arch
        if not p.exists():
            continue
        T = np.stack([huella(a) for a in np.load(p)["X"]])
        sim = np.concatenate([np.maximum((H[i:i + 500] @ T.T).max(1), (H2[i:i + 500] @ T.T).max(1))
                              for i in range(0, len(H), 500)])
        quitar |= sim >= 0.95
        print(f"  casi copias de {arch}: {(sim >= 0.95).sum()}")
    quitar |= es_video
    # 2. grupos: por nombre y por casi copia (unión de conjuntos)
    padre = list(range(len(y)))
    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]; i = padre[i]
        return i
    por_nombre = defaultdict(list)
    for i, r in enumerate(rutas):
        g = grupo_por_nombre(*r.split("/"))
        if g:
            por_nombre[g].append(i)
    for idx in por_nombre.values():
        for i in idx[1:]:
            padre[raiz(i)] = raiz(idx[0])
    for i in range(0, len(H), 500):
        S = H[i:i + 500] @ H.T
        for a, b in zip(*np.where(S >= 0.95)):
            if i + a != b:
                padre[raiz(i + a)] = raiz(b)
    grupo = np.array([raiz(i) for i in range(len(y))])
    # reparto por clase: grupos completos a test / val / train
    rng = np.random.default_rng(args.semilla)
    split = np.full(len(y), "train", dtype=object)
    for c in sorted(set(y.tolist())):
        gs = np.unique(grupo[(y == c) & ~quitar]); rng.shuffle(gs)
        total = ((y == c) & ~quitar).sum(); acum = 0
        for g in gs:
            m = (grupo == g) & ~quitar
            if acum < args.frac_test * total:
                split[m] = "test"
            elif acum < (args.frac_test + args.frac_val) * total:
                split[m] = "val"
            acum += m.sum()
    for s in ("train", "val", "test"):
        m = (split == s) & ~quitar
        np.savez(CACHE / f"usuario_{s}.npz", X=X[m], y=y[m], vid=np.array([f"usuario/g{g}" for g in grupo[m]]))
        print(f"usuario_{s}: {m.sum()} imágenes, {len(set(grupo[m]))} grupos, por clase {np.bincount(y[m], minlength=7)}")
    print(f"descartadas: {quitar.sum()} ({es_video.sum()} frames del video + {(quitar & ~es_video).sum()} casi copias de pruebas)")


if __name__ == "__main__":
    main()
