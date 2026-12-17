"""Prepara el dataset propio (dataset/<clase>/*.jpg) en cache/usuario_{train,val,test}.npz.

Clases del zip -> índices del modelo de 7 clases:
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

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from comun import ALTO_CACHE, ANCHO_CACHE, CARPETA_CACHE, CARPETA_DATASETS, recortar_a_16x9

# =====================================================================================================
# 1. CONFIGURACIÓN
# =====================================================================================================
CARPETA_DATASET = CARPETA_DATASETS / "dataset"
# Carpeta del zip -> índice de clase del modelo de 7 clases
CARPETA_A_CLASE = {"terremoto": 0, "inundacion": 1, "tornado": 2, "incendio": 3, "tsunami": 6}
NUMERO_CLASES_MODELO = 7
MARCA_FRAMES_VIDEO = "/revision_"     # imágenes que son frames del video de prueba
FRACCION_VALIDACION = 0.15
FRACCION_PRUEBA = 0.15
SEMILLA = 42

# Casi copias
UMBRAL_CASI_COPIA = 0.95              # similitud (producto punto de huellas) desde la que dos imágenes son "la misma"
TAMANO_HUELLA = (32, 24)              # miniatura (ancho, alto) con la que se comparan
BLOQUE_COMPARACION = 500              # imágenes que se comparan a la vez (limita la memoria)
PRUEBAS_A_PROTEGER = ("val.npz", "test.npz", "medic_val.npz", "medic_test.npz")

# Patrones de nombre que indican que varias imágenes son de la misma serie o video
PATRONES_SERIE = (r"^(tohoku_\d+)_", r"^(tornado\d+)_", r"^(sismo_q\d)_", r"^(japon)_", r"^(vista)_",
                  r"^(b46d01)-", r"^(\d+)_\d+$")


def leer_opciones():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(CARPETA_DATASET), help="carpeta con una subcarpeta por clase")
    ap.add_argument("--cache", default=str(CARPETA_CACHE), help="carpeta de la caché (.npz)")
    ap.add_argument("--frac-val", type=float, default=FRACCION_VALIDACION)
    ap.add_argument("--frac-test", type=float, default=FRACCION_PRUEBA)
    ap.add_argument("--semilla", type=int, default=SEMILLA)
    return ap.parse_args()


opciones = leer_opciones()
CARPETA_DATASET = Path(opciones.dataset)
CARPETA_SALIDA = Path(opciones.cache)
FRACCION_VALIDACION = opciones.frac_val
FRACCION_PRUEBA = opciones.frac_test
SEMILLA = opciones.semilla


# =====================================================================================================
# 2. FUNCIONES
# =====================================================================================================
def huella(imagen: np.ndarray) -> np.ndarray:
    """Miniatura 32x24 normalizada: dos imágenes casi iguales tienen producto punto cercano a 1."""
    x = np.asarray(Image.fromarray(imagen).resize(TAMANO_HUELLA, Image.BILINEAR), np.float32).flatten()
    x -= x.mean()
    return x / (np.linalg.norm(x) + 1e-6)


def grupo_por_nombre(clase: str, nombre_archivo: str) -> str | None:
    """Nombre de la serie a la que pertenece la imagen, o None si es una imagen suelta."""
    base = nombre_archivo.rsplit(".", 1)[0]
    for patron in PATRONES_SERIE:
        coincidencia = re.match(patron, base)
        if coincidencia:
            return f"{clase}/{coincidencia.group(1)}"
    return None  # imagen suelta (ndi_*, *_train, extra_*): se agrupa solo por similitud


def similitud_maxima(huellas_a: np.ndarray, huellas_b: np.ndarray) -> np.ndarray:
    """Para cada imagen de A, la similitud con su imagen más parecida de B (por bloques)."""
    return np.concatenate([(huellas_a[i:i + BLOQUE_COMPARACION] @ huellas_b.T).max(1)
                           for i in range(0, len(huellas_a), BLOQUE_COMPARACION)])


# =====================================================================================================
# 3. PROCESO
# =====================================================================================================
def main():
    # --- 3.1 Lectura ---
    rutas, clases, X, completas = [], [], [], []
    for carpeta in sorted(CARPETA_DATASET.iterdir()):
        if carpeta.is_dir() and carpeta.name in CARPETA_A_CLASE:
            for archivo in sorted(carpeta.glob("*.jpg")):
                rutas.append(f"{carpeta.name}/{archivo.name}")
                clases.append(CARPETA_A_CLASE[carpeta.name])
                imagen = Image.open(archivo).convert("RGB")
                X.append(recortar_a_16x9(imagen))                                              # recorte 16:9
                completas.append(np.asarray(imagen.resize((ANCHO_CACHE, ALTO_CACHE), Image.BILINEAR)))  # sin recorte
    X = np.stack(X)
    y = np.array(clases, np.int32)
    rutas = np.array(rutas)

    # --- 3.2 Regla 1: frames del video de prueba, aparte ---
    es_frame_video = np.array([MARCA_FRAMES_VIDEO in r for r in rutas])
    print(f"{len(y)} imágenes; {es_frame_video.sum()} son frames del video de prueba (revision_*)")
    np.savez(CARPETA_SALIDA / "usuario_video.npz", X=X[es_frame_video], y=y[es_frame_video], vid=rutas[es_frame_video])

    # --- 3.3 Regla 3: casi copias de val/test de otros datasets ---
    huellas = np.stack([huella(a) for a in X])
    # Se compara con el recorte 16:9 y con la imagen completa (otros datasets pudieron recortar distinto).
    huellas_completas = np.stack([huella(a) for a in completas])
    del completas
    quitar = np.zeros(len(y), bool)
    for archivo in PRUEBAS_A_PROTEGER:
        ruta = CARPETA_SALIDA / archivo
        if not ruta.exists():
            continue
        huellas_prueba = np.stack([huella(a) for a in np.load(ruta)["X"]])
        similitud = np.maximum(similitud_maxima(huellas, huellas_prueba),
                               similitud_maxima(huellas_completas, huellas_prueba))
        quitar |= similitud >= UMBRAL_CASI_COPIA
        print(f"  casi copias de {archivo}: {(similitud >= UMBRAL_CASI_COPIA).sum()}")
    quitar |= es_frame_video

    # --- 3.4 Regla 2: grupos por nombre de serie y por casi copia (unión de conjuntos) ---
    padre = list(range(len(y)))

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    por_nombre = defaultdict(list)
    for i, ruta in enumerate(rutas):
        serie = grupo_por_nombre(*ruta.split("/"))
        if serie:
            por_nombre[serie].append(i)
    for indices in por_nombre.values():
        for i in indices[1:]:
            padre[raiz(i)] = raiz(indices[0])
    for inicio in range(0, len(huellas), BLOQUE_COMPARACION):
        similitud = huellas[inicio:inicio + BLOQUE_COMPARACION] @ huellas.T
        for a, b in zip(*np.where(similitud >= UMBRAL_CASI_COPIA)):
            if inicio + a != b:
                padre[raiz(inicio + a)] = raiz(b)
    grupo = np.array([raiz(i) for i in range(len(y))])

    # --- 3.5 Reparto por clase: grupos completos a test, luego a val, y el resto a train ---
    rng = np.random.default_rng(SEMILLA)
    conjunto = np.full(len(y), "train", dtype=object)
    for clase in sorted(set(y.tolist())):
        grupos_clase = np.unique(grupo[(y == clase) & ~quitar])
        rng.shuffle(grupos_clase)
        total = ((y == clase) & ~quitar).sum()
        acumulado = 0
        for g in grupos_clase:
            del_grupo = (grupo == g) & ~quitar
            if acumulado < FRACCION_PRUEBA * total:
                conjunto[del_grupo] = "test"
            elif acumulado < (FRACCION_PRUEBA + FRACCION_VALIDACION) * total:
                conjunto[del_grupo] = "val"
            acumulado += del_grupo.sum()

    # --- 3.6 Guardado ---
    for nombre in ("train", "val", "test"):
        m = (conjunto == nombre) & ~quitar
        np.savez(CARPETA_SALIDA / f"usuario_{nombre}.npz", X=X[m], y=y[m],
                 vid=np.array([f"usuario/g{g}" for g in grupo[m]]))
        print(f"usuario_{nombre}: {m.sum()} imágenes, {len(set(grupo[m]))} grupos, "
              f"por clase {np.bincount(y[m], minlength=NUMERO_CLASES_MODELO)}")
    print(f"descartadas: {quitar.sum()} ({es_frame_video.sum()} frames del video + "
          f"{(quitar & ~es_frame_video).sum()} casi copias de pruebas)")


if __name__ == "__main__":
    main()
