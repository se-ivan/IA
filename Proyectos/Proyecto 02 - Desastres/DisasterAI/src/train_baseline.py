"""Línea base: primera CNN (desde cero) entrenada con los frames de DisasterView.

Es la corrida piloto original (27.4% en prueba). Se conserva para comparar contra los modelos mejorados.
Las imágenes se separan por video de origen para reducir la fuga de frames casi idénticos.
Es un clasificador de escenas, no un detector de cajas.

Uso:  .venv311/bin/python src/train_baseline.py

Salidas: models/cnn_disasterview_baseline.keras y reports/tables/cnn_disasterview_*.{csv,json}
"""
from __future__ import annotations

import json
import os
import random
from collections import defaultdict

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # menos mensajes de TensorFlow en la terminal

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from comun import CARPETA_DATASETS, CARPETA_MODELOS, CARPETA_REPORTES, CLASES_4

# =====================================================================================================
# 1. CONFIGURACIÓN
# =====================================================================================================
# --- Datos ---
CARPETA_IMAGENES = CARPETA_DATASETS / "datasets" / "disasterview" / "disasterview-raw" / "images"
CLASES = CLASES_4
EXTENSIONES = {".jpg", ".jpeg", ".png"}
FRACCION_PRUEBA = 0.15                # fracción de videos de cada clase que van a prueba
FRACCION_VALIDACION = 0.15            # fracción de videos de cada clase que van a validación
MAX_IMAGENES_POR_CLASE = {"train": 700, "val": 250, "test": 250}   # corrida piloto: pocas imágenes
SEMILLA = 42

# --- Red neuronal ---
TAMANO_IMAGEN = (128, 128)            # (alto, ancho) de entrada
FILTROS_POR_BLOQUE = (32, 64, 128)    # 3 bloques convolucionales
PENDIENTE_LEAKY_RELU = 0.1
NEURONAS_DENSA = 128
DROPOUT = 0.35

# --- Entrenamiento ---
EPOCAS = 5
TAMANO_LOTE = 32
TASA_APRENDIZAJE = 1e-3               # Adam
PACIENCIA = 3                         # épocas sin mejorar val_loss antes de parar
BUFFER_BARAJADO = 4096

# --- Salida ---
RUTA_MODELO = CARPETA_MODELOS / "cnn_disasterview_baseline.keras"
CARPETA_TABLAS = CARPETA_REPORTES / "tables"


# =====================================================================================================
# 2. DATOS: lista de imágenes y división por video
# =====================================================================================================
def indexar_y_dividir():
    random.seed(SEMILLA)
    imagenes_por_clase: dict[str, list[tuple[str, str]]] = defaultdict(list)   # clase -> [(ruta, video)]
    for clase in CLASES:
        for carpeta_video in sorted(p for p in (CARPETA_IMAGENES / clase).iterdir() if p.is_dir()):
            for ruta in (p for p in carpeta_video.rglob("*") if p.suffix.lower() in EXTENSIONES):
                imagenes_por_clase[clase].append((str(ruta), carpeta_video.name))

    rutas = {"train": [], "val": [], "test": []}
    etiquetas = {"train": [], "val": [], "test": []}
    resumen = {}
    for indice_clase, clase in enumerate(CLASES):
        por_video: dict[str, list[str]] = defaultdict(list)
        for ruta, video in imagenes_por_clase[clase]:
            por_video[video].append(ruta)
        videos = sorted(por_video)
        random.Random(SEMILLA + indice_clase).shuffle(videos)
        if len(videos) < 3:
            raise ValueError(f"Se requieren al menos 3 grupos de origen para {clase}; hay {len(videos)}")
        n_prueba = max(1, round(len(videos) * FRACCION_PRUEBA))
        n_validacion = max(1, round(len(videos) * FRACCION_VALIDACION))
        videos_prueba = set(videos[:n_prueba])
        videos_validacion = set(videos[n_prueba:n_prueba + n_validacion])

        disponibles = {"train": [], "val": [], "test": []}
        conteo = {"groups": len(videos), "available_train": 0, "available_val": 0, "available_test": 0}
        for video, rutas_video in por_video.items():
            if video in videos_prueba:
                conjunto = "test"
            elif video in videos_validacion:
                conjunto = "val"
            else:
                conjunto = "train"
            disponibles[conjunto].extend(rutas_video)
            conteo[f"available_{conjunto}"] += len(rutas_video)
        for conjunto in ("train", "val", "test"):
            candidatas = disponibles[conjunto]
            random.Random(SEMILLA + indice_clase * 100 + len(conjunto)).shuffle(candidatas)
            elegidas = candidatas[:MAX_IMAGENES_POR_CLASE[conjunto]]
            rutas[conjunto].extend(elegidas)
            etiquetas[conjunto].extend([indice_clase] * len(elegidas))
            conteo[conjunto] = len(elegidas)
        resumen[clase] = conteo

    def barajar(lista_rutas, lista_etiquetas):
        orden = np.arange(len(lista_rutas))
        np.random.default_rng(SEMILLA).shuffle(orden)
        return np.asarray(lista_rutas)[orden], np.asarray(lista_etiquetas, dtype=np.int32)[orden]

    train = barajar(rutas["train"], etiquetas["train"])
    val = barajar(rutas["val"], etiquetas["val"])
    test = barajar(rutas["test"], etiquetas["test"])
    return train, val, test, resumen


def crear_dataset(rutas, etiquetas, entrenamiento=False):
    ds = tf.data.Dataset.from_tensor_slices((rutas, etiquetas))
    if entrenamiento:
        ds = ds.shuffle(min(len(rutas), BUFFER_BARAJADO), seed=SEMILLA, reshuffle_each_iteration=True)

    def leer(ruta, etiqueta):
        imagen = tf.io.decode_image(tf.io.read_file(ruta), channels=3, expand_animations=False)
        imagen.set_shape([None, None, 3])
        imagen = tf.image.resize(imagen, TAMANO_IMAGEN)
        return imagen, tf.one_hot(etiqueta, len(CLASES))

    return ds.map(leer, num_parallel_calls=tf.data.AUTOTUNE).batch(TAMANO_LOTE).prefetch(tf.data.AUTOTUNE)


# =====================================================================================================
# 3. MODELO
# =====================================================================================================
def construir_modelo():
    entrada = tf.keras.Input(shape=(*TAMANO_IMAGEN, 3))
    x = tf.keras.layers.Rescaling(1 / 255.0)(entrada)                     # píxeles de 0..255 a 0..1
    for filtros in FILTROS_POR_BLOQUE:
        x = tf.keras.layers.Conv2D(filtros, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.LeakyReLU(negative_slope=PENDIENTE_LEAKY_RELU)(x)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(NEURONAS_DENSA, activation="relu")(x)
    x = tf.keras.layers.Dropout(DROPOUT)(x)
    salida = tf.keras.layers.Dense(len(CLASES), activation="softmax")(x)
    modelo = tf.keras.Model(entrada, salida, name="disasterview_cnn_baseline")
    modelo.compile(optimizer=tf.keras.optimizers.Adam(TASA_APRENDIZAJE), loss="categorical_crossentropy",
                   metrics=["accuracy"])
    return modelo


# =====================================================================================================
# 4. ENTRENAMIENTO, EVALUACIÓN Y GUARDADO
# =====================================================================================================
def main():
    CARPETA_MODELOS.mkdir(exist_ok=True)
    CARPETA_TABLAS.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(SEMILLA)
    train, val, test, resumen_split = indexar_y_dividir()
    print("Split por video/evento:", json.dumps(resumen_split, indent=2), flush=True)

    modelo = construir_modelo()
    modelo.summary()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=PACIENCIA, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(RUTA_MODELO, monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.CSVLogger(CARPETA_TABLAS / "cnn_disasterview_training.csv"),
    ]
    historial = modelo.fit(crear_dataset(*train, entrenamiento=True), validation_data=crear_dataset(*val),
                           epochs=EPOCAS, callbacks=callbacks, verbose=1)

    modelo = tf.keras.models.load_model(RUTA_MODELO)
    probabilidades = modelo.predict(crear_dataset(*test), verbose=1)
    y_real = test[1]
    y_pred = probabilidades.argmax(axis=1)
    reporte = classification_report(y_real, y_pred, labels=range(len(CLASES)), target_names=CLASES,
                                    output_dict=True, zero_division=0)
    matriz = confusion_matrix(y_real, y_pred, labels=range(len(CLASES)))
    resultado = {
        "model": "CNN diseñada desde cero; clasificador de escenas, no detector de cajas",
        "dataset": "DisasterView RAW",
        "classes": CLASES,
        "image_size": TAMANO_IMAGEN,
        "epochs_completed": len(historial.epoch),
        "split_by_source_video": resumen_split,
        "test_samples": len(y_real),
        "metrics": reporte,
        "confusion_matrix": matriz.tolist(),
        "limitation": "Corrida piloto balanceada y limitada por clase; solo cuatro clases disponibles, "
                      "no incluye tsunami ni escenas sin desastre. Dominio aéreo/UAV.",
    }
    (CARPETA_TABLAS / "cnn_disasterview_results.json").write_text(json.dumps(resultado, ensure_ascii=False, indent=2) + "\n")
    with (CARPETA_TABLAS / "cnn_disasterview_confusion_matrix.csv").open("w") as archivo:
        archivo.write("true/predicted," + ",".join(CLASES) + "\n")
        for nombre, fila in zip(CLASES, matriz):
            archivo.write(nombre + "," + ",".join(map(str, fila)) + "\n")
    print("TEST:", json.dumps({"accuracy": reporte["accuracy"], "macro avg": reporte["macro avg"]}, indent=2), flush=True)
    print("Saved model:", RUTA_MODELO, flush=True)


if __name__ == "__main__":
    main()
