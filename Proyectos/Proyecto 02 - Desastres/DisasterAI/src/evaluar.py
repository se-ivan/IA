"""Evalúa un modelo de 4 clases guardado, en val y test (split oficial por video), con y sin TTA.

Uso:  .venv311/bin/python src/evaluar.py [models/cnn_mejorada.keras]

Salidas: reports/tables/resultados_<nombre>.json y reports/tables/confusion_test_<nombre>.csv
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # menos mensajes de TensorFlow en la terminal
import tensorflow as tf
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, f1_score

from comun import CARPETA_CACHE, CARPETA_MODELOS, CARPETA_TABLAS, CLASES_4, cargar_npz, exactitud_por_video
from comun_modelo import predecir

# =====================================================================================================
# 1. CONFIGURACIÓN
# =====================================================================================================
CLASES = CLASES_4
NUMERO_CLASES = len(CLASES)
MODELO = Path(sys.argv[1]) if len(sys.argv) > 1 else CARPETA_MODELOS / "cnn_mejorada.keras"
# Las carpetas se pueden cambiar con variables de entorno (útil para evaluar en otra computadora).
CARPETA_DATOS = Path(os.environ.get("DISASTER_CACHE", CARPETA_CACHE))
CARPETA_RESULTADOS = Path(os.environ.get("DISASTER_REPORTS", CARPETA_TABLAS))
CONJUNTOS = ("val", "test")
TAMANO_LOTE_PREDICCION = 256

# =====================================================================================================
# 2. MODELO
# =====================================================================================================
CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
modelo = tf.keras.models.load_model(MODELO)
ALTO_ENTRADA, ANCHO_ENTRADA = modelo.input_shape[1:3]


def redimensionar(imagenes):
    return tf.image.resize(imagenes, (ALTO_ENTRADA, ANCHO_ENTRADA))


# =====================================================================================================
# 3. EVALUACIÓN
# =====================================================================================================
def medir(probabilidades, y, videos) -> dict:
    """Métricas por imagen y por video (votación: promedio de probabilidades de los frames de cada video)."""
    prediccion = probabilidades.argmax(1)
    lista_videos, y_video, pred_video = exactitud_por_video(probabilidades, y, videos)
    return {"accuracy": float((prediccion == y).mean()),
            "macro_f1": float(f1_score(y, prediccion, average="macro")),
            "balanced_accuracy": float(balanced_accuracy_score(y, prediccion)),
            "n_imagenes": int(len(y)),
            "video_accuracy": float((y_video == pred_video).mean()),
            "video_macro_f1": float(f1_score(y_video, pred_video, average="macro")),
            "n_videos": int(len(lista_videos)),
            "report": classification_report(y, prediccion, target_names=CLASES, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(y, prediccion, labels=range(NUMERO_CLASES)).tolist(),
            "video_confusion_matrix": confusion_matrix(y_video, pred_video, labels=range(NUMERO_CLASES)).tolist()}


def guardar_matriz_confusion(matriz, ruta: Path):
    with ruta.open("w") as archivo:
        archivo.write("real/predicho," + ",".join(CLASES) + "\n")
        for nombre, fila in zip(CLASES, matriz):
            archivo.write(nombre + "," + ",".join(map(str, fila)) + "\n")


resultados = {"modelo": MODELO.name}
for conjunto in CONJUNTOS:
    X, y, videos = cargar_npz(CARPETA_DATOS / f"{conjunto}.npz")
    for usar_tta in (False, True):
        probabilidades = predecir(modelo, X, redimensionar, usar_tta=usar_tta, tamano_lote=TAMANO_LOTE_PREDICCION)
        metricas = medir(probabilidades, y, videos)
        clave = f"{conjunto}_{'tta' if usar_tta else 'simple'}"
        resultados[clave] = metricas
        print(f"{clave:12s} imagen: acc={metricas['accuracy']:.3f} macroF1={metricas['macro_f1']:.3f} | "
              f"video: acc={metricas['video_accuracy']:.3f} ({metricas['n_videos']} videos)")
        if conjunto == "test" and usar_tta:
            guardar_matriz_confusion(metricas["confusion_matrix"], CARPETA_RESULTADOS / f"confusion_test_{MODELO.stem}.csv")

# =====================================================================================================
# 4. GUARDADO
# =====================================================================================================
(CARPETA_RESULTADOS / f"resultados_{MODELO.stem}.json").write_text(
    json.dumps(resultados, ensure_ascii=False, indent=2) + "\n")
