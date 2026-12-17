"""Convierte MEDIC (fotos de desastres de redes sociales, nivel de calle) a cache/medic_{train,val,test}.npz.

MEDIC: Alam et al. 2023, https://crisisnlp.qcri.org/medic/  (copia: https://doi.org/10.57945/manara.27852075)
Licencia CC BY-NC-SA 4.0 (solo uso no comercial; citar el artículo).
Descomprime MEDIC.tar.gz en  Proyecto 02 - Desastres/Dataset/MEDIC/  (debe quedar MEDIC_train.tsv ahí).

- Se usa la tarea "disaster_types" y el split oficial (train / dev / test) del dataset.
- 'other_disaster' se descarta (mezcla de cosas que no son ninguna de nuestras clases).
- Para no saturar la memoria y no desbalancear, se toma como máximo --max-train fotos por clase en train
  (sin desastre y terremoto tienen muchas más) y --max-eval de sin desastre en dev/test.
- Cada foto se recorta al centro a 16:9 y se reduce a 144x256, como los frames de video.

Uso:  .venv311/bin/python src/preparar_medic.py [--medic ruta/a/MEDIC]
"""
from __future__ import annotations

import argparse
import csv
import random
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from comun import ANCHO_CACHE, ALTO_CACHE, CARPETA_CACHE, CARPETA_DATASETS, CLASES_6, recortar_a_16x9

# =====================================================================================================
# 1. CONFIGURACIÓN
# =====================================================================================================
CARPETA_MEDIC = CARPETA_DATASETS / "MEDIC"
# Etiqueta de MEDIC -> índice de clase del modelo de 6 clases
ETIQUETA_A_CLASE = {"earthquake": 0,     # terremoto
                    "flood": 1,          # inundación
                    "hurricane": 2,      # tornado/huracán
                    "fire": 3,           # incendio
                    "landslide": 4,      # deslave
                    "not_disaster": 5}   # sin desastre
COLUMNA_ETIQUETA = "disaster_types"
# Split de MEDIC -> nombre que usamos en la caché
SPLITS = (("train", "train"), ("dev", "val"), ("test", "test"))
MAX_TRAIN_POR_CLASE = 5000
MAX_SIN_DESASTRE_EVAL = 1500
SEMILLA = 42
IMAGENES_POR_TAREA = 64


def leer_opciones():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--medic", default=str(CARPETA_MEDIC), help="carpeta de MEDIC (con MEDIC_train.tsv)")
    ap.add_argument("--salida", default=str(CARPETA_CACHE), help="carpeta donde se guardan los .npz")
    ap.add_argument("--max-train", type=int, default=MAX_TRAIN_POR_CLASE, help="máximo de fotos por clase en train")
    ap.add_argument("--max-eval", type=int, default=MAX_SIN_DESASTRE_EVAL, help="máximo de 'sin desastre' en dev y test")
    return ap.parse_args()


opciones = leer_opciones()
CARPETA_MEDIC = Path(opciones.medic)
MAX_TRAIN_POR_CLASE = opciones.max_train
MAX_SIN_DESASTRE_EVAL = opciones.max_eval


# =====================================================================================================
# 2. LECTURA DE UNA FOTO
# =====================================================================================================
def leer_foto(ruta_relativa: str):
    """Foto -> arreglo 144x256 RGB, o None si el archivo está dañado."""
    try:
        imagen = Image.open(CARPETA_MEDIC / ruta_relativa)
        imagen.draft("RGB", (ANCHO_CACHE * 2, ALTO_CACHE * 2))   # decodifica el JPEG a menor resolución
        return recortar_a_16x9(imagen.convert("RGB"))
    except Exception:
        return None


# =====================================================================================================
# 3. SELECCIÓN Y GUARDADO POR SPLIT
# =====================================================================================================
def main():
    salida = Path(opciones.salida)
    salida.mkdir(parents=True, exist_ok=True)
    ya_usadas = set()
    for split_medic, nombre in SPLITS:
        with open(CARPETA_MEDIC / f"MEDIC_{split_medic}.tsv") as tsv:
            filas = [f for f in csv.DictReader(tsv, delimiter="\t") if f[COLUMNA_ETIQUETA] in ETIQUETA_A_CLASE]
        rng = random.Random(SEMILLA)
        por_etiqueta = {}
        for fila in filas:
            por_etiqueta.setdefault(fila[COLUMNA_ETIQUETA], []).append(fila)
        seleccion = []
        for etiqueta, filas_etiqueta in sorted(por_etiqueta.items()):
            rng.shuffle(filas_etiqueta)
            if split_medic == "train":
                tope = MAX_TRAIN_POR_CLASE
            else:
                tope = MAX_SIN_DESASTRE_EVAL if etiqueta == "not_disaster" else len(filas_etiqueta)
            seleccion += filas_etiqueta[:tope]

        rutas = [fila["image_path"] for fila in seleccion]
        assert not ya_usadas & set(rutas), "la misma foto aparece en dos splits"
        ya_usadas |= set(rutas)

        with Pool() as procesos:
            imagenes = procesos.map(leer_foto, rutas, chunksize=IMAGENES_POR_TAREA)
        validas = [i for i, imagen in enumerate(imagenes) if imagen is not None]
        X = np.stack([imagenes[i] for i in validas])
        y = np.array([ETIQUETA_A_CLASE[seleccion[i][COLUMNA_ETIQUETA]] for i in validas], np.int32)
        origen = np.array(["medic/" + rutas[i] for i in validas])
        np.savez(salida / f"medic_{nombre}.npz", X=X, y=y, vid=origen)
        print(f"{nombre}: {len(y)} fotos (fallaron {len(rutas) - len(validas)}), "
              f"por clase {np.bincount(y, minlength=len(CLASES_6))}", flush=True)


if __name__ == "__main__":
    main()
