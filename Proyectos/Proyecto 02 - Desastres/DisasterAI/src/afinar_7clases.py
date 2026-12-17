"""Afinado rápido: parte del modelo de 6 clases (entrenado desde cero por nosotros) y le agrega TSUNAMI
usando el dataset propio, sin volver a entrenar 3 horas.

No usa pesos de terceros: los pesos de partida son los de models/cnn_6clases.keras.

Clases: 0 terremoto | 1 inundación | 2 tornado/huracán | 3 incendio | 4 deslave | 5 sin desastre | 6 tsunami

Datos (todos en cache/):
  dron    = DisasterView      train.npz / val.npz / test.npz        (split por video)
  calle   = MEDIC             medic_{train,val,test}.npz            (split oficial)
  usuario = dataset propio    usuario_{train,val,test}.npz          (split por grupo; sin frames del video de prueba)

Cada época toma --muestras imágenes con muestreo ponderado: todas las clases pesan igual y, dentro de cada clase,
cada origen (dron / calle / usuario) pesa igual. Así una época es corta, pero ve de todo.
La mejor época se elige con el PROMEDIO de exactitud en las tres validaciones. Test se usa una sola vez al final.

Uso:  .venv311/bin/python src/afinar_7clases.py

Salidas: models/cnn_<tag>.keras + .json (clases), reports/tables/entrenamiento_<tag>.json y resultados_<tag>.json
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
from sklearn.metrics import confusion_matrix, f1_score

from comun import (ALTO_CACHE, ANCHO_CACHE, CARPETA_CACHE, CARPETA_MODELOS, CARPETA_TABLAS, CLASES_7, NOMBRES_7,
                   cargar_npz, exactitud_por_video)
from comun_modelo import aplicar_mixup, crear_aumentacion, crear_optimizador, predecir

# =====================================================================================================
# 1. CONFIGURACIÓN (todos los valores que se pueden ajustar)
# =====================================================================================================
# --- Datos ---
CLASES = CLASES_7
NOMBRES = NOMBRES_7
NUMERO_CLASES = len(CLASES)
INDICE_TSUNAMI = 6
INDICE_INUNDACION = 1
# Archivos de cada origen: (entrenamiento, validación, prueba)
ORIGENES = {"dron": ("train", "val", "test"),
            "calle": ("medic_train", "medic_val", "medic_test"),
            "usuario": ("usuario_train", "usuario_val", "usuario_test")}
MAX_VALIDACION_POR_ORIGEN = 1500      # dron y calle se validan con 1500 imágenes fijas (época más rápida)
SEMILLA_VALIDACION = 0                # semilla para elegir esas 1500 imágenes
EXPONENTE_PESO_VIDEO = 0.5            # peso de cada imagen = (1 / imágenes de su video o grupo) ** exponente

# --- Modelo de partida ---
MODELO_BASE = CARPETA_MODELOS / "cnn_6clases.keras"
ALTO_ENTRADA, ANCHO_ENTRADA = 96, 176  # tamaño de entrada del modelo de 6 clases (la aumentación lo necesita)
# La neurona nueva de tsunami arranca como una copia de la de inundación (agua), pero más débil y menos probable:
ESCALA_PESOS_TSUNAMI = 0.5            # pesos de tsunami = 0.5 x pesos de inundación
AJUSTE_SESGO_TSUNAMI = -1.0           # sesgo de tsunami = sesgo de inundación - 1

# --- Entrenamiento ---
EPOCAS = 10
MUESTRAS_POR_EPOCA = 14000            # imágenes que se sortean en cada época
TAMANO_LOTE = 64
TASA_APRENDIZAJE = 5e-4               # tasa máxima (más baja que al entrenar desde cero: solo se afina)
FRACCION_TASA_INICIAL = 0.1           # la tasa empieza en 5e-5 y sube hasta 5e-4...
EPOCAS_CALENTAMIENTO = 1              # ...durante la primera época; luego baja en coseno hasta 0
DECAIMIENTO_PESOS = 1e-4              # weight decay de AdamW
SUAVIZADO_ETIQUETAS = 0.1             # label smoothing
MIXUP_ALFA = 0.2
SEMILLA = 7

# --- Evaluación ---
TAMANO_LOTE_PREDICCION = 256

# --- Salida ---
ETIQUETA = "7clases"                  # nombre de los archivos: models/cnn_<etiqueta>.keras


def leer_opciones():
    """Permite cambiar desde la terminal los valores de arriba sin editar el archivo."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(CARPETA_CACHE), help="carpeta con los .npz de los tres orígenes")
    ap.add_argument("--base", default=str(MODELO_BASE), help="modelo de 6 clases del que se parte")
    ap.add_argument("--out", default=str(CARPETA_MODELOS), help="carpeta donde se guarda el modelo")
    ap.add_argument("--reports", default=str(CARPETA_TABLAS), help="carpeta de las tablas de resultados")
    ap.add_argument("--epochs", type=int, default=EPOCAS, help="épocas")
    ap.add_argument("--muestras", type=int, default=MUESTRAS_POR_EPOCA, help="imágenes por época")
    ap.add_argument("--batch", type=int, default=TAMANO_LOTE, help="tamaño de lote")
    ap.add_argument("--lr", type=float, default=TASA_APRENDIZAJE, help="tasa de aprendizaje máxima")
    ap.add_argument("--mixup", type=float, default=MIXUP_ALFA, help="alfa de mixup")
    ap.add_argument("--tag", default=ETIQUETA, help="nombre de los archivos de salida")
    return ap.parse_args()


opciones = leer_opciones()
EPOCAS = opciones.epochs
MUESTRAS_POR_EPOCA = opciones.muestras
TAMANO_LOTE = opciones.batch
TASA_APRENDIZAJE = opciones.lr
MIXUP_ALFA = opciones.mixup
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
train = {origen: cargar_npz(CARPETA_DATOS / f"{archivos[0]}.npz") for origen, archivos in ORIGENES.items()}
val = {origen: cargar_npz(CARPETA_DATOS / f"{archivos[1]}.npz") for origen, archivos in ORIGENES.items()}
for origen in ORIGENES:
    print(f"{origen:8s} train {np.bincount(train[origen][1], minlength=NUMERO_CLASES)}  "
          f"val {np.bincount(val[origen][1], minlength=NUMERO_CLASES)}", flush=True)

# Validación más chica para que cada época sea rápida (fija, la misma para todas las épocas).
rng_validacion = np.random.default_rng(SEMILLA_VALIDACION)
for origen in ("dron", "calle"):
    X, y, videos = val[origen]
    elegidas = np.sort(rng_validacion.choice(len(y), min(MAX_VALIDACION_POR_ORIGEN, len(y)), replace=False))
    val[origen] = (X[elegidas], y[elegidas], videos[elegidas])

# Probabilidad de sortear cada imagen de entrenamiento:
#   1. Las imágenes de un mismo video o grupo no dominan: (1 / imágenes del grupo) ** exponente.
#   2. Todas las clases pesan lo mismo y, dentro de cada clase, cada origen que la tiene pesa lo mismo.
pesos = {}
for origen, (X, y, videos) in train.items():
    _, grupo_de_cada_imagen, imagenes_por_grupo = np.unique(videos, return_inverse=True, return_counts=True)
    pesos[origen] = (1.0 / imagenes_por_grupo[grupo_de_cada_imagen]) ** EXPONENTE_PESO_VIDEO
for clase in range(NUMERO_CLASES):
    origenes_con_clase = [o for o in ORIGENES if (train[o][1] == clase).any()]
    for origen in origenes_con_clase:
        de_la_clase = train[origen][1] == clase
        pesos[origen][de_la_clase] *= 1.0 / (len(origenes_con_clase) * pesos[origen][de_la_clase].sum())
referencias = [(origen, i) for origen in ORIGENES for i in range(len(train[origen][1]))]   # (origen, índice)
probabilidad_sorteo = np.concatenate([pesos[o] for o in ORIGENES])
probabilidad_sorteo /= probabilidad_sorteo.sum()
peso_total = sum(p.sum() for p in pesos.values())
print("peso total por origen:", {o: round(float(pesos[o].sum() / peso_total), 3) for o in ORIGENES}, flush=True)

# =====================================================================================================
# 3. LOTES Y AUMENTACIÓN
# =====================================================================================================
def generador_entrenamiento():
    """Cada época sortea MUESTRAS_POR_EPOCA imágenes (con reemplazo) según probabilidad_sorteo."""
    while True:
        sorteadas = np.random.default_rng().choice(len(referencias), MUESTRAS_POR_EPOCA, p=probabilidad_sorteo)
        for inicio in range(0, MUESTRAS_POR_EPOCA - TAMANO_LOTE + 1, TAMANO_LOTE):
            lote = [referencias[k] for k in sorteadas[inicio:inicio + TAMANO_LOTE]]
            yield (np.stack([train[origen][0][i] for origen, i in lote]),
                   np.array([train[origen][1][i] for origen, i in lote], np.int32))


aumentacion = crear_aumentacion(ALTO_ENTRADA, ANCHO_ENTRADA, nombre=None)


def preparar_lote_entrenamiento(imagenes, etiquetas):
    imagenes = aumentacion(tf.cast(imagenes, tf.float32), training=True)
    return aplicar_mixup(imagenes, tf.one_hot(etiquetas, NUMERO_CLASES), MIXUP_ALFA)


datos_entrenamiento = tf.data.Dataset.from_generator(generador_entrenamiento, output_signature=(
    tf.TensorSpec((None, ALTO_CACHE, ANCHO_CACHE, 3), tf.uint8), tf.TensorSpec((None,), tf.int32)))
datos_entrenamiento = datos_entrenamiento.map(preparar_lote_entrenamiento,
                                              num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)

# =====================================================================================================
# 4. MODELO: mismo cuerpo que el de 6 clases, capa final de 7 salidas (las 6 viejas se copian)
# =====================================================================================================
base = tf.keras.models.load_model(opciones.base)
assert tuple(base.input_shape[1:3]) == (ALTO_ENTRADA, ANCHO_ENTRADA), "el modelo base tiene otro tamaño de entrada"
penultima_capa = base.layers[-2].output
salida = tf.keras.layers.Dense(NUMERO_CLASES, activation="softmax", name="salida_7")(penultima_capa)
modelo = tf.keras.Model(base.input, salida, name="cnn_desastres_7clases")

pesos_viejos, sesgo_viejo = base.layers[-1].get_weights()
pesos_nuevos, sesgo_nuevo = modelo.layers[-1].get_weights()
pesos_nuevos[:, :6] = pesos_viejos
sesgo_nuevo[:6] = sesgo_viejo
pesos_nuevos[:, INDICE_TSUNAMI] = pesos_viejos[:, INDICE_INUNDACION] * ESCALA_PESOS_TSUNAMI
sesgo_nuevo[INDICE_TSUNAMI] = sesgo_viejo[INDICE_INUNDACION] + AJUSTE_SESGO_TSUNAMI
modelo.layers[-1].set_weights([pesos_nuevos, sesgo_nuevo])

# =====================================================================================================
# 5. ENTRENAMIENTO
# =====================================================================================================
pasos_por_epoca = MUESTRAS_POR_EPOCA // TAMANO_LOTE
optimizador = crear_optimizador(TASA_APRENDIZAJE, pasos_totales=pasos_por_epoca * EPOCAS,
                                pasos_calentamiento=pasos_por_epoca * EPOCAS_CALENTAMIENTO,
                                fraccion_tasa_inicial=FRACCION_TASA_INICIAL, decaimiento_pesos=DECAIMIENTO_PESOS)
modelo.compile(optimizer=optimizador,
               loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=SUAVIZADO_ETIQUETAS),
               metrics=["accuracy"])
redimensionar = tf.keras.layers.Resizing(ALTO_ENTRADA, ANCHO_ENTRADA)
ruta_modelo = CARPETA_SALIDA / f"cnn_{ETIQUETA}.keras"


class ValidacionPorOrigen(tf.keras.callbacks.Callback):
    """Al final de cada época mide la exactitud en val de cada origen y guarda el modelo si mejora el promedio."""

    def __init__(self):
        super().__init__()
        self.mejor_promedio = -1
        self.historial = []

    def on_epoch_end(self, epoch, logs=None):
        exactitud = {origen: float((predecir(self.model, X, redimensionar, usar_tta=False,
                                             tamano_lote=TAMANO_LOTE_PREDICCION).argmax(1) == y).mean())
                     for origen, (X, y, _) in val.items()}
        promedio = float(np.mean(list(exactitud.values())))
        self.historial.append({"epoca": epoch + 1, **exactitud, "promedio": promedio,
                               "train_acc": float(logs["accuracy"])})
        mejora = promedio > self.mejor_promedio
        if mejora:
            self.mejor_promedio = promedio
            self.model.save(ruta_modelo)
        print(f"  val por origen {json.dumps({k: round(v, 3) for k, v in exactitud.items()})} promedio {promedio:.3f}"
              + ("  <- mejor, guardado" if mejora else ""), flush=True)


validacion = ValidacionPorOrigen()
inicio = time.time()
modelo.fit(datos_entrenamiento, steps_per_epoch=pasos_por_epoca, epochs=EPOCAS, callbacks=[validacion], verbose=2)
print("tiempo", round(time.time() - inicio), "s", flush=True)
(CARPETA_RESULTADOS / f"entrenamiento_{ETIQUETA}.json").write_text(json.dumps(validacion.historial, indent=2))
(CARPETA_SALIDA / f"cnn_{ETIQUETA}.json").write_text(
    json.dumps({"classes": CLASES, "nombres": NOMBRES}, ensure_ascii=False, indent=2))
del train

# =====================================================================================================
# 6. EVALUACIÓN EN TEST (mejor época, con TTA)
# =====================================================================================================
mejor_modelo = tf.keras.models.load_model(ruta_modelo)
resultados = {"args": vars(opciones), "nombres": NOMBRES, "val": validacion.historial}
for origen, archivos in ORIGENES.items():
    X, y, videos = cargar_npz(CARPETA_DATOS / f"{archivos[2]}.npz")
    probabilidades = predecir(mejor_modelo, X, redimensionar, usar_tta=True, tamano_lote=TAMANO_LOTE_PREDICCION)
    prediccion = probabilidades.argmax(1)
    clases_presentes = sorted(set(y.tolist()))
    resultado = {"n": int(len(y)), "accuracy": float((prediccion == y).mean()),
                 "macro_f1": float(f1_score(y, prediccion, labels=clases_presentes, average="macro")),
                 "recall": {NOMBRES[c]: float((prediccion[y == c] == c).mean()) for c in clases_presentes},
                 "confusion_matrix": confusion_matrix(y, prediccion, labels=range(NUMERO_CLASES)).tolist()}
    if origen == "dron":
        resultado["accuracy_solo_4_clases"] = float((probabilidades[:, :4].argmax(1) == y).mean())
        _, y_video, pred_video = exactitud_por_video(probabilidades, y, videos)
        resultado["video_accuracy"] = float(np.mean(y_video == pred_video))
    resultados[f"{origen}_test"] = resultado
    print(f"TEST {origen}: " + json.dumps({k: (round(x, 3) if isinstance(x, float) else x)
                                          for k, x in resultado.items() if k != "confusion_matrix"},
                                         ensure_ascii=False), flush=True)

# =====================================================================================================
# 7. GUARDADO
# =====================================================================================================
(CARPETA_RESULTADOS / f"resultados_{ETIQUETA}.json").write_text(json.dumps(resultados, ensure_ascii=False, indent=2))
