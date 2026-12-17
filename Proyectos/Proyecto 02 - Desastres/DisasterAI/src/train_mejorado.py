"""Entrena la CNN mejorada de 4 clases (desde cero, sin pesos preentrenados) con los frames de dron.

- Usa el split oficial por video de DisasterView (split_manifest.json): ningún video aparece en más de un
  conjunto, así que la prueba mide qué tan bien generaliza a videos nuevos.
- Test se usa una sola vez, al final. La mejor época y el uso de TTA se eligieron con validación.

Antes de correrlo:  .venv311/bin/python src/preparar_datos.py      (crea cache/train.npz, val.npz, test.npz)
Entrenar:           .venv311/bin/python src/train_mejorado.py      (24 épocas, ~3 min por época en CPU)

Salidas: models/cnn_<tag>.keras, reports/tables/entrenamiento_<tag>.csv y resultados_<tag>.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # menos mensajes de TensorFlow en la terminal
import numpy as np
import tensorflow as tf
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, f1_score

from comun import CARPETA_CACHE, CARPETA_MODELOS, CARPETA_TABLAS, CLASES_4, cargar_npz, exactitud_por_video
from comun_modelo import aplicar_mixup, construir_cnn, crear_aumentacion, crear_optimizador, predecir

# =====================================================================================================
# 1. CONFIGURACIÓN (todos los valores que se pueden ajustar)
# =====================================================================================================
# --- Datos ---
CLASES = CLASES_4                     # terremoto, inundación, tornado, incendio
NUMERO_CLASES = len(CLASES)

# --- Red neuronal ---
ALTO_ENTRADA, ANCHO_ENTRADA = 96, 176  # tamaño con el que entra la imagen a la red (16:9 aprox.)
ANCHO_BASE = 32                       # filtros del primer bloque; se duplican en cada bloque (32-64-128-256)
DROPOUT = 0.4                         # fracción de neuronas que se apagan al azar antes de la capa final
REGULARIZACION_L2 = 1e-4              # castigo a pesos grandes en las convoluciones

# --- Entrenamiento ---
EPOCAS = 24
TAMANO_LOTE = 64                      # imágenes por paso de entrenamiento
TASA_APRENDIZAJE = 2e-3               # tasa máxima, después del calentamiento
FRACCION_TASA_INICIAL = 0.1           # la tasa empieza en 2e-4 y sube hasta 2e-3...
EPOCAS_CALENTAMIENTO = 2              # ...durante las 2 primeras épocas; luego baja en coseno hasta 0
DECAIMIENTO_PESOS = 1e-4              # weight decay de AdamW
SUAVIZADO_ETIQUETAS = 0.1             # label smoothing: la clase correcta vale 0.925 en vez de 1
MIXUP_ALFA = 0.2                      # 0 = sin mixup
EXPONENTE_PESO_VIDEO = 0.5            # peso de cada frame = (1 / frames de su video) ** exponente
SEMILLA = 42

# --- Evaluación ---
TAMANO_LOTE_PREDICCION = 256

# --- Salida ---
ETIQUETA = "mejorada"                 # nombre de los archivos: models/cnn_<etiqueta>.keras


def leer_opciones():
    """Permite cambiar desde la terminal los valores de arriba sin editar el archivo."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(CARPETA_CACHE), help="carpeta con train.npz, val.npz y test.npz")
    ap.add_argument("--out", default=str(CARPETA_MODELOS), help="carpeta donde se guarda el modelo")
    ap.add_argument("--reports", default=str(CARPETA_TABLAS), help="carpeta de las tablas de resultados")
    ap.add_argument("--epochs", type=int, default=EPOCAS, help="épocas")
    ap.add_argument("--size", type=int, nargs=2, default=[ALTO_ENTRADA, ANCHO_ENTRADA], help="alto y ancho de entrada")
    ap.add_argument("--width", type=int, default=ANCHO_BASE, help="filtros del primer bloque")
    ap.add_argument("--batch", type=int, default=TAMANO_LOTE, help="tamaño de lote")
    ap.add_argument("--lr", type=float, default=TASA_APRENDIZAJE, help="tasa de aprendizaje máxima")
    ap.add_argument("--tag", default=ETIQUETA, help="nombre de los archivos de salida")
    ap.add_argument("--mixup", type=float, default=MIXUP_ALFA, help="alfa de mixup (0 = sin mixup)")
    ap.add_argument("--peso-video", type=float, default=EXPONENTE_PESO_VIDEO,
                    help="0 = sin ajuste, 0.5 = 1/sqrt(frames del video), 1 = cada video pesa igual")
    return ap.parse_args()


opciones = leer_opciones()
EPOCAS = opciones.epochs
ALTO_ENTRADA, ANCHO_ENTRADA = opciones.size
ANCHO_BASE = opciones.width
TAMANO_LOTE = opciones.batch
TASA_APRENDIZAJE = opciones.lr
MIXUP_ALFA = opciones.mixup
EXPONENTE_PESO_VIDEO = opciones.peso_video
ETIQUETA = opciones.tag
CARPETA_DATOS = Path(opciones.data)
CARPETA_SALIDA = Path(opciones.out)
CARPETA_RESULTADOS = Path(opciones.reports)
CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
tf.keras.utils.set_random_seed(SEMILLA)

# =====================================================================================================
# 2. DATOS
# =====================================================================================================
X_train, y_train, video_train = cargar_npz(CARPETA_DATOS / "train.npz")
X_val, y_val, video_val = cargar_npz(CARPETA_DATOS / "val.npz")
X_test, y_test, video_test = cargar_npz(CARPETA_DATOS / "test.npz")

# Ningún video puede estar en dos conjuntos (si no, la prueba sería tramposa).
assert not (set(video_train) & set(video_test)), "fuga: videos compartidos entre train y test"
assert not (set(video_train) & set(video_val)), "fuga: videos compartidos entre train y val"
assert not (set(video_val) & set(video_test)), "fuga: videos compartidos entre val y test"
print("train", np.bincount(y_train), "val", np.bincount(y_val), "test", np.bincount(y_test), flush=True)

# Peso de cada imagen de entrenamiento:
#   1. Los frames de un video largo no dominan: cada frame pesa (1 / frames de su video) ** exponente.
#   2. Todas las clases pesan lo mismo (tornado tiene 4 veces más frames que terremoto).
#   3. Se normaliza para que el peso promedio sea 1.
_, video_de_cada_imagen, frames_por_video = np.unique(video_train, return_inverse=True, return_counts=True)
peso_muestra = (1.0 / frames_por_video[video_de_cada_imagen]) ** EXPONENTE_PESO_VIDEO
for clase in range(NUMERO_CLASES):
    peso_muestra[y_train == clase] *= 1.0 / peso_muestra[y_train == clase].sum()
peso_muestra = (peso_muestra * len(peso_muestra) / peso_muestra.sum()).astype(np.float32)

# =====================================================================================================
# 3. LOTES Y AUMENTACIÓN
# =====================================================================================================
aumentacion = crear_aumentacion(ALTO_ENTRADA, ANCHO_ENTRADA)
redimensionar = tf.keras.layers.Resizing(ALTO_ENTRADA, ANCHO_ENTRADA)   # para validación y prueba (sin cambios)


def preparar_lote_entrenamiento(imagenes, etiquetas, pesos):
    imagenes = aumentacion(tf.cast(imagenes, tf.float32), training=True)
    etiquetas = tf.one_hot(etiquetas, NUMERO_CLASES)
    if MIXUP_ALFA <= 0:
        return imagenes, etiquetas, pesos
    return aplicar_mixup(imagenes, etiquetas, MIXUP_ALFA, pesos)


def crear_dataset(X, y, entrenamiento: bool):
    if entrenamiento:
        ds = tf.data.Dataset.from_tensor_slices((X, y, peso_muestra))
        ds = ds.shuffle(len(X), seed=SEMILLA, reshuffle_each_iteration=True)
        ds = ds.batch(TAMANO_LOTE, drop_remainder=True)
        ds = ds.map(preparar_lote_entrenamiento, num_parallel_calls=tf.data.AUTOTUNE)
        return ds.prefetch(tf.data.AUTOTUNE)
    ds = tf.data.Dataset.from_tensor_slices((X, y)).batch(TAMANO_LOTE)
    ds = ds.map(lambda imagenes, etiquetas: (redimensionar(tf.cast(imagenes, tf.float32)),
                                             tf.one_hot(etiquetas, NUMERO_CLASES)),
                num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


# =====================================================================================================
# 4. MODELO
# =====================================================================================================
modelo = construir_cnn(ALTO_ENTRADA, ANCHO_ENTRADA, NUMERO_CLASES, ANCHO_BASE, DROPOUT, REGULARIZACION_L2,
                       nombre="cnn_desastres_mejorada")
print("parametros", modelo.count_params(), flush=True)

# =====================================================================================================
# 5. ENTRENAMIENTO
# =====================================================================================================
datos_entrenamiento = crear_dataset(X_train, y_train, entrenamiento=True)
pasos_por_epoca = len(X_train) // TAMANO_LOTE
optimizador = crear_optimizador(TASA_APRENDIZAJE, pasos_totales=pasos_por_epoca * EPOCAS,
                                pasos_calentamiento=pasos_por_epoca * EPOCAS_CALENTAMIENTO,
                                fraccion_tasa_inicial=FRACCION_TASA_INICIAL, decaimiento_pesos=DECAIMIENTO_PESOS)
modelo.compile(optimizer=optimizador,
               loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=SUAVIZADO_ETIQUETAS),
               metrics=["accuracy"])

ruta_modelo = CARPETA_SALIDA / f"cnn_{ETIQUETA}.keras"
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(ruta_modelo, monitor="val_accuracy", save_best_only=True),  # mejor época
    tf.keras.callbacks.CSVLogger(CARPETA_RESULTADOS / f"entrenamiento_{ETIQUETA}.csv"),
]
inicio = time.time()
historial = modelo.fit(datos_entrenamiento, validation_data=crear_dataset(X_val, y_val, entrenamiento=False),
                       epochs=EPOCAS, callbacks=callbacks, verbose=2)
print("tiempo", time.time() - inicio, flush=True)

# =====================================================================================================
# 6. EVALUACIÓN (mejor época, con TTA)
# =====================================================================================================
# TTA: promedia la imagen original, espejada y un recorte central. Se eligió porque mejoró la exactitud
# en VALIDACIÓN (66.1% -> 67.2%), no por mirar test.
mejor_modelo = tf.keras.models.load_model(ruta_modelo)


def evaluar(X, y, videos, nombre):
    probabilidades = predecir(mejor_modelo, X, redimensionar, usar_tta=True, tamano_lote=TAMANO_LOTE_PREDICCION)
    prediccion = probabilidades.argmax(1)
    resultado = {"accuracy": float((prediccion == y).mean()),
                 "macro_f1": float(f1_score(y, prediccion, average="macro")),
                 "balanced_accuracy": float(balanced_accuracy_score(y, prediccion))}
    lista_videos, y_video, pred_video = exactitud_por_video(probabilidades, y, videos)
    resultado.update(video_accuracy=float((y_video == pred_video).mean()),
                     video_macro_f1=float(f1_score(y_video, pred_video, average="macro")),
                     n_videos=int(len(lista_videos)))
    resultado["report"] = classification_report(y, prediccion, target_names=CLASES, output_dict=True, zero_division=0)
    resultado["confusion_matrix"] = confusion_matrix(y, prediccion, labels=range(NUMERO_CLASES)).tolist()
    print(nombre, json.dumps({k: v for k, v in resultado.items() if k != "report"}, indent=1), flush=True)
    return resultado


resultados = {"args": vars(opciones), "epochs": len(historial.epoch),
              "val": evaluar(X_val, y_val, video_val, "VAL"),
              "test": evaluar(X_test, y_test, video_test, "TEST")}

# =====================================================================================================
# 7. GUARDADO
# =====================================================================================================
(CARPETA_RESULTADOS / f"resultados_{ETIQUETA}.json").write_text(json.dumps(resultados, ensure_ascii=False, indent=2))
