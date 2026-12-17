"""Entrena la CNN de 6 clases (desde cero, sin pesos preentrenados) con fotos de dron y de nivel de calle.

Datos:
  - DisasterView (dron): cache/{train,val,test}.npz              -> se crean con src/preparar_datos.py
  - MEDIC (redes sociales, nivel de calle): cache/medic_*.npz     -> se crean con src/preparar_medic.py

Clases (los índices 0-3 son los mismos de DisasterView, así que sus etiquetas no cambian):
  0 terremoto | 1 inundación | 2 tornado/huracán | 3 incendio | 4 deslave | 5 sin desastre

Reglas para que la evaluación sea honesta:
  - DisasterView: split oficial por video. MEDIC: split oficial train/dev/test del dataset.
  - La época se elige con validación (unión de val de ambos). Test se usa una sola vez al final
    y se reporta por separado: test dron (DisasterView) y test calle (MEDIC).

Uso:              .venv311/bin/python src/train_6clases.py
Si se cortó:      .venv311/bin/python src/train_6clases.py --continuar models/cnn_6clases.keras --epochs 9 --lr 3e-4

Salidas: models/cnn_<tag>.keras + .json (clases), reports/tables/entrenamiento_<tag>.csv y resultados_<tag>.json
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

from comun import (ALTO_CACHE, ANCHO_CACHE, CARPETA_CACHE, CARPETA_MODELOS, CARPETA_TABLAS, CLASES_6, NOMBRES_6,
                   cargar_npz, exactitud_por_video)
from comun_modelo import aplicar_mixup, construir_cnn, crear_aumentacion, crear_optimizador, predecir

# =====================================================================================================
# 1. CONFIGURACIÓN (todos los valores que se pueden ajustar)
# =====================================================================================================
# --- Datos ---
CLASES = CLASES_6
NOMBRES = NOMBRES_6
NUMERO_CLASES = len(CLASES)
FRACCION_PESO_CALLE = 0.5             # en cada clase con ambos orígenes, la mitad del peso va a calle (MEDIC)
EXPONENTE_PESO_VIDEO = 0.5            # peso de cada frame de dron = (1 / frames de su video) ** exponente

# --- Red neuronal ---
ALTO_ENTRADA, ANCHO_ENTRADA = 96, 176  # tamaño con el que entra la imagen a la red
ANCHO_BASE = 32                       # filtros del primer bloque; se duplican en cada bloque (32-64-128-256)
DROPOUT = 0.4                         # fracción de neuronas que se apagan al azar antes de la capa final
REGULARIZACION_L2 = 1e-4              # castigo a pesos grandes en las convoluciones

# --- Entrenamiento ---
EPOCAS = 24
TAMANO_LOTE = 64
TASA_APRENDIZAJE = 2e-3               # tasa máxima, después del calentamiento
FRACCION_TASA_INICIAL = 0.1           # la tasa empieza en 2e-4 y sube hasta 2e-3...
EPOCAS_CALENTAMIENTO = 2              # ...durante las 2 primeras épocas; luego baja en coseno hasta 0
DECAIMIENTO_PESOS = 1e-4              # weight decay de AdamW
SUAVIZADO_ETIQUETAS = 0.1             # label smoothing
MIXUP_ALFA = 0.2                      # 0 = sin mixup
SEMILLA = 42

# --- Evaluación ---
TAMANO_LOTE_PREDICCION = 256

# --- Salida ---
ETIQUETA = "6clases"                  # nombre de los archivos: models/cnn_<etiqueta>.keras


def leer_opciones():
    """Permite cambiar desde la terminal los valores de arriba sin editar el archivo."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(CARPETA_CACHE), help="carpeta con los .npz de dron y de MEDIC")
    ap.add_argument("--out", default=str(CARPETA_MODELOS), help="carpeta donde se guarda el modelo")
    ap.add_argument("--reports", default=str(CARPETA_TABLAS), help="carpeta de las tablas de resultados")
    ap.add_argument("--epochs", type=int, default=EPOCAS, help="épocas")
    ap.add_argument("--size", type=int, nargs=2, default=[ALTO_ENTRADA, ANCHO_ENTRADA], help="alto y ancho de entrada")
    ap.add_argument("--width", type=int, default=ANCHO_BASE, help="filtros del primer bloque")
    ap.add_argument("--batch", type=int, default=TAMANO_LOTE, help="tamaño de lote")
    ap.add_argument("--lr", type=float, default=TASA_APRENDIZAJE, help="tasa de aprendizaje máxima")
    ap.add_argument("--mixup", type=float, default=MIXUP_ALFA, help="alfa de mixup (0 = sin mixup)")
    ap.add_argument("--peso-video", type=float, default=EXPONENTE_PESO_VIDEO, help="exponente del peso por video")
    ap.add_argument("--peso-calle", type=float, default=FRACCION_PESO_CALLE,
                    help="fracción del peso de cada clase que va a fotos de calle (MEDIC) vs. dron (DisasterView)")
    ap.add_argument("--tag", default=ETIQUETA, help="nombre de los archivos de salida")
    ap.add_argument("--continuar", default=None,
                    help="modelo .keras para seguir entrenando (p. ej. si se cortó la corrida); "
                         "usa --lr como tasa inicial sin calentamiento")
    ap.add_argument("--mejor-val", type=float, default=None,
                    help="con --continuar: solo guarda si supera esta exactitud de validación")
    ap.add_argument("--max-pasos", type=int, default=0, help="solo para pruebas rápidas: limita pasos por época")
    return ap.parse_args()


opciones = leer_opciones()
EPOCAS = opciones.epochs
ALTO_ENTRADA, ANCHO_ENTRADA = opciones.size
ANCHO_BASE = opciones.width
TAMANO_LOTE = opciones.batch
TASA_APRENDIZAJE = opciones.lr
MIXUP_ALFA = opciones.mixup
EXPONENTE_PESO_VIDEO = opciones.peso_video
FRACCION_PESO_CALLE = opciones.peso_calle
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
# Test se carga hasta el final (ahorra memoria y garantiza que no se toca durante el entrenamiento).
conjuntos = {}
for split in ("train", "val"):
    conjuntos[f"dron_{split}"] = cargar_npz(CARPETA_DATOS / f"{split}.npz")
    conjuntos[f"calle_{split}"] = cargar_npz(CARPETA_DATOS / f"medic_{split}.npz")
for nombre, (X, y, _) in conjuntos.items():
    print(f"{nombre:12s} {len(y):6d} imágenes  por clase {np.bincount(y, minlength=NUMERO_CLASES)}", flush=True)

# Entrenamiento = dron + calle juntos
X_dron, y_dron, video_dron = conjuntos.pop("dron_train")
X_calle, y_calle, video_calle = conjuntos.pop("calle_train")
X_train = np.concatenate([X_dron, X_calle])
y_train = np.concatenate([y_dron, y_calle])
video_train = np.concatenate([video_dron, video_calle])
es_calle = np.r_[np.zeros(len(y_dron), bool), np.ones(len(y_calle), bool)]
del X_dron, X_calle
assert not set(video_train) & set(conjuntos["dron_val"][2]), "fuga: videos de DisasterView compartidos"
assert not set(video_train) & set(conjuntos["calle_val"][2]), "fuga: imágenes de MEDIC compartidas"

# Peso de cada imagen de entrenamiento:
#   1. Los frames de un mismo video de dron pesan (1 / frames del video) ** exponente (no dominan los largos).
#   2. Dentro de cada clase, una fracción fija del peso va a calle y el resto a dron (si la clase tiene ambos).
#   3. Todas las clases pesan lo mismo y el peso promedio es 1.
_, video_de_cada_imagen, frames_por_video = np.unique(video_train, return_inverse=True, return_counts=True)
peso_muestra = (1.0 / frames_por_video[video_de_cada_imagen]) ** EXPONENTE_PESO_VIDEO
for clase in range(NUMERO_CLASES):
    de_la_clase = y_train == clase
    tiene_ambos = es_calle[de_la_clase].any() and (~es_calle[de_la_clase]).any()
    for de_calle, fraccion in ((True, FRACCION_PESO_CALLE), (False, 1 - FRACCION_PESO_CALLE)):
        seleccion = de_la_clase & (es_calle == de_calle)
        if seleccion.any():
            peso_muestra[seleccion] *= (fraccion if tiene_ambos else 1.0) / peso_muestra[seleccion].sum()
peso_muestra = (peso_muestra * len(peso_muestra) / peso_muestra.sum()).astype(np.float32)

# =====================================================================================================
# 3. LOTES Y AUMENTACIÓN
# =====================================================================================================
aumentacion = crear_aumentacion(ALTO_ENTRADA, ANCHO_ENTRADA)
redimensionar = tf.keras.layers.Resizing(ALTO_ENTRADA, ANCHO_ENTRADA)   # para validación y prueba (sin cambios)


def lotes(X, y, pesos=None, barajar=False):
    """Dataset por lotes a partir de un generador: evita que TensorFlow copie todas las imágenes otra vez."""
    def generador():
        orden = np.arange(len(X))
        if barajar:
            np.random.default_rng().shuffle(orden)   # sin semilla: cada época baraja distinto
        # al entrenar se descarta el último lote incompleto
        hasta = (len(orden) // TAMANO_LOTE) * TAMANO_LOTE if barajar else len(orden)
        for inicio in range(0, hasta, TAMANO_LOTE):
            indices = np.sort(orden[inicio:inicio + TAMANO_LOTE])
            yield (X[indices], y[indices], pesos[indices]) if pesos is not None else (X[indices], y[indices])

    firma = [tf.TensorSpec((None, ALTO_CACHE, ANCHO_CACHE, 3), tf.uint8), tf.TensorSpec((None,), tf.int32)]
    if pesos is not None:
        firma.append(tf.TensorSpec((None,), tf.float32))
    return tf.data.Dataset.from_generator(generador, output_signature=tuple(firma))


def preparar_lote_entrenamiento(imagenes, etiquetas, pesos):
    imagenes = aumentacion(tf.cast(imagenes, tf.float32), training=True)
    etiquetas = tf.one_hot(etiquetas, NUMERO_CLASES)
    if MIXUP_ALFA <= 0:
        return imagenes, etiquetas, pesos
    return aplicar_mixup(imagenes, etiquetas, MIXUP_ALFA, pesos)


def datos_entrenamiento():
    ds = lotes(X_train, y_train, peso_muestra, barajar=True)
    ds = ds.map(preparar_lote_entrenamiento, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def datos_evaluacion(X, y):
    ds = lotes(X, y).map(lambda imagenes, etiquetas: (redimensionar(tf.cast(imagenes, tf.float32)),
                                                      tf.one_hot(etiquetas, NUMERO_CLASES)),
                         num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


# Validación = unión de val dron + val calle (así la época elegida sirve para ambos tipos de imagen).
X_val = np.concatenate([conjuntos["dron_val"][0], conjuntos["calle_val"][0]])
y_val = np.concatenate([conjuntos["dron_val"][1], conjuntos["calle_val"][1]])

# =====================================================================================================
# 4. MODELO
# =====================================================================================================
if opciones.continuar:
    modelo = tf.keras.models.load_model(opciones.continuar)
else:
    modelo = construir_cnn(ALTO_ENTRADA, ANCHO_ENTRADA, NUMERO_CLASES, ANCHO_BASE, DROPOUT, REGULARIZACION_L2,
                           nombre="cnn_desastres_6clases")
print("parametros", modelo.count_params(), flush=True)

# =====================================================================================================
# 5. ENTRENAMIENTO
# =====================================================================================================
pasos_por_epoca = len(X_train) // TAMANO_LOTE
if opciones.max_pasos:
    pasos_por_epoca = min(pasos_por_epoca, opciones.max_pasos)
if opciones.continuar:
    # Tramo final del coseno: baja de --lr a 0 en las épocas que faltan (sin calentamiento).
    tasa = tf.keras.optimizers.schedules.CosineDecay(TASA_APRENDIZAJE, decay_steps=pasos_por_epoca * EPOCAS)
    optimizador = tf.keras.optimizers.AdamW(tasa, weight_decay=DECAIMIENTO_PESOS)
else:
    optimizador = crear_optimizador(TASA_APRENDIZAJE, pasos_totales=pasos_por_epoca * EPOCAS,
                                    pasos_calentamiento=pasos_por_epoca * EPOCAS_CALENTAMIENTO,
                                    fraccion_tasa_inicial=FRACCION_TASA_INICIAL, decaimiento_pesos=DECAIMIENTO_PESOS)
modelo.compile(optimizer=optimizador,
               loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=SUAVIZADO_ETIQUETAS),
               metrics=["accuracy"])

ruta_modelo = CARPETA_SALIDA / f"cnn_{ETIQUETA}.keras"
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(ruta_modelo, monitor="val_accuracy", save_best_only=True,
                                       initial_value_threshold=opciones.mejor_val),     # guarda la mejor época
    tf.keras.callbacks.CSVLogger(CARPETA_RESULTADOS / f"entrenamiento_{ETIQUETA}.csv", append=bool(opciones.continuar)),
]
inicio = time.time()
historial = modelo.fit(datos_entrenamiento().repeat(), steps_per_epoch=pasos_por_epoca,
                       validation_data=datos_evaluacion(X_val, y_val),
                       epochs=EPOCAS, callbacks=callbacks, verbose=2)
print("tiempo", round(time.time() - inicio), "s", flush=True)
del X_train, X_val

mejor_modelo = tf.keras.models.load_model(ruta_modelo)
(CARPETA_SALIDA / f"cnn_{ETIQUETA}.json").write_text(
    json.dumps({"classes": CLASES, "nombres": NOMBRES}, ensure_ascii=False, indent=2))

# =====================================================================================================
# 6. EVALUACIÓN (mejor época, con TTA)
# =====================================================================================================
def evaluar(nombre, X, y, videos):
    probabilidades = predecir(mejor_modelo, X, redimensionar, usar_tta=True, tamano_lote=TAMANO_LOTE_PREDICCION)
    prediccion = probabilidades.argmax(1)
    clases_presentes = sorted(set(y.tolist()))
    resultado = {"n_imagenes": int(len(y)), "accuracy": float((prediccion == y).mean()),
                 "macro_f1": float(f1_score(y, prediccion, labels=clases_presentes, average="macro")),
                 "balanced_accuracy": float(balanced_accuracy_score(y, prediccion)),
                 "report": classification_report(y, prediccion, labels=range(NUMERO_CLASES), target_names=NOMBRES,
                                                 output_dict=True, zero_division=0),
                 "confusion_matrix": confusion_matrix(y, prediccion, labels=range(NUMERO_CLASES)).tolist()}
    if nombre.startswith("dron"):
        # Comparación justa con el modelo de 4 clases: solo se acepta una de las 4 clases de dron.
        prediccion_4 = probabilidades[:, :4].argmax(1)
        resultado["accuracy_solo_4_clases"] = float((prediccion_4 == y).mean())
        lista_videos, y_video, pred_video = exactitud_por_video(probabilidades, y, videos)
        resultado["video_accuracy"] = float((y_video == pred_video).mean())
        resultado["n_videos"] = int(len(lista_videos))
    print(nombre, json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in resultado.items()
                              if k not in ("report", "confusion_matrix")}), flush=True)
    return resultado


conjuntos["dron_test"] = cargar_npz(CARPETA_DATOS / "test.npz")
conjuntos["calle_test"] = cargar_npz(CARPETA_DATOS / "medic_test.npz")
resultados = {"args": vars(opciones), "classes": CLASES, "nombres": NOMBRES, "epochs": len(historial.epoch)}
for nombre in ("dron_val", "calle_val", "dron_test", "calle_test"):
    resultados[nombre] = evaluar(nombre, *conjuntos[nombre])

# =====================================================================================================
# 7. GUARDADO
# =====================================================================================================
(CARPETA_RESULTADOS / f"resultados_{ETIQUETA}.json").write_text(json.dumps(resultados, ensure_ascii=False, indent=2))
