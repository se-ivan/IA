"""Convierte el dataset AIDER (fotos aéreas de emergencias) a cache/extra_aider.npz.

AIDER: https://zenodo.org/records/3888300 (CC BY 4.0, Kyrkou y Theocharides, 2020).
Descarga AIDER.zip y descomprímelo en  Proyecto 2/Dataset/AIDER/  (carpetas fire, flooded_areas, ...).

Mapeo de clases: collapsed_building -> earthquake, flooded_areas -> flood, fire -> wildfire.
'normal' y 'traffic_incident' no se usan (no hay clase equivalente); AIDER no trae tornados.
Las imágenes se recortan al centro a 16:9 y se reducen a 144x256, igual que DisasterView.
Se agrupan de 30 en 30 (archivos consecutivos suelen venir de la misma fuente) para el peso por grupo.

Uso:  .venv311/bin/python src/preparar_aider.py
      .venv311/bin/python src/train_mejorado.py --extra cache/extra_aider.npz --tag aider
"""
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT.parent / "Dataset" / "AIDER"
MAPA = {"collapsed_building": 0, "flooded_areas": 1, "fire": 3}  # índices de CLASSES

X, y, grupo = [], [], []
for carpeta, clase in MAPA.items():
    for i, f in enumerate(sorted((SRC / carpeta).glob("*.jpg"))):
        im = Image.open(f).convert("RGB"); w, h = im.size
        if w / h > 16 / 9:
            nw = int(h * 16 / 9); im = im.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
        else:
            nh = int(w * 9 / 16); im = im.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
        X.append(np.asarray(im.resize((256, 144), Image.BILINEAR))); y.append(clase)
        grupo.append(f"aider/{carpeta}/grupo{i // 30:03d}")
(ROOT / "cache").mkdir(exist_ok=True)
np.savez(ROOT / "cache" / "extra_aider.npz", X=np.stack(X), y=np.array(y, np.int32), vid=np.array(grupo))
print("AIDER:", len(y), "imágenes; por clase", np.bincount(y, minlength=4))
