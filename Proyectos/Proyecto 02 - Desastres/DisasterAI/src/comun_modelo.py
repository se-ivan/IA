"""Piezas de TensorFlow que comparten los scripts de entrenamiento y evaluación.

Secciones:
  1. Aumentación de datos (valores fijos para todo el proyecto)
  2. Arquitectura de la CNN (desde cero, sin pesos preentrenados)
  3. Mixup
  4. Optimizador y tasa de aprendizaje
  5. Predicción con TTA
"""
from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf

from comun import ALTO_CACHE, ANCHO_CACHE, vistas_tta

capas = tf.keras.layers

# =====================================================================================================
# 1. AUMENTACIÓN DE DATOS
# =====================================================================================================
# Cambios aleatorios que se aplican a cada imagen de entrenamiento (nunca a validación ni a prueba).
# Hacen que la red no se aprenda de memoria la posición exacta, el brillo o el encuadre de cada video.
FRACCION_RECORTE = 0.85       # recorte aleatorio del 85% del alto y del ancho (zoom y desplazamiento)
ROTACION_MAXIMA = 0.04        # rotación de hasta ±4% de vuelta completa (≈ ±14°)
BRILLO_MAXIMO = 0.15          # cambio de brillo de hasta ±15%
CONTRASTE_MAXIMO = 0.2        # cambio de contraste de hasta ±20%


def crear_aumentacion(alto_entrada: int, ancho_entrada: int, nombre: str | None = "aumentacion"):
    """Capa que recorta, redimensiona a la entrada de la red, espeja, rota y cambia brillo y contraste."""
    pasos = [
        capas.RandomCrop(int(ALTO_CACHE * FRACCION_RECORTE), int(ANCHO_CACHE * FRACCION_RECORTE)),
        capas.Resizing(alto_entrada, ancho_entrada),
        capas.RandomFlip("horizontal"),
        capas.RandomRotation(ROTACION_MAXIMA),
        capas.RandomBrightness(BRILLO_MAXIMO),
        capas.RandomContrast(CONTRASTE_MAXIMO),
    ]
    return tf.keras.Sequential(pasos, name=nombre) if nombre else tf.keras.Sequential(pasos)


# =====================================================================================================
# 2. ARQUITECTURA DE LA CNN
# =====================================================================================================
ACTIVACION = "swish"


def conv_bn(x, filtros: int, regularizacion_l2: float, kernel: int = 3, paso: int = 1):
    """Convolución + normalización por lotes + activación swish."""
    x = capas.Conv2D(filtros, kernel, strides=paso, padding="same", use_bias=False,
                     kernel_regularizer=tf.keras.regularizers.l2(regularizacion_l2))(x)
    x = capas.BatchNormalization()(x)
    return capas.Activation(ACTIVACION)(x)


def bloque_residual(x, filtros: int, regularizacion_l2: float):
    """Dos convoluciones con conexión de atajo (skip): permite entrenar una red más profunda desde cero."""
    atajo = x
    x = conv_bn(x, filtros, regularizacion_l2)
    x = capas.Conv2D(filtros, 3, padding="same", use_bias=False,
                     kernel_regularizer=tf.keras.regularizers.l2(regularizacion_l2))(x)
    x = capas.BatchNormalization()(x)
    if atajo.shape[-1] != filtros:   # si cambia el número de canales, el atajo se ajusta con una conv 1x1
        atajo = capas.Conv2D(filtros, 1, use_bias=False)(atajo)
        atajo = capas.BatchNormalization()(atajo)
    return capas.Activation(ACTIVACION)(capas.Add()([x, atajo]))


def construir_cnn(alto_entrada: int, ancho_entrada: int, numero_clases: int, ancho_base: int,
                  dropout: float, regularizacion_l2: float, nombre: str) -> tf.keras.Model:
    """CNN propia: entrada -> conv de entrada -> 4 bloques residuales con max pooling -> conv -> GAP -> salida.

    Con entrada 96x176 los mapas quedan: 48x88 -> 24x44 -> 12x22 -> 6x11 -> 3x5.
    Los filtros se duplican en cada bloque: ancho_base, 2x, 4x y 8x (32, 64, 128, 256 con ancho_base=32).
    """
    entrada = tf.keras.Input((alto_entrada, ancho_entrada, 3))
    x = capas.Rescaling(1 / 127.5, offset=-1)(entrada)               # píxeles de 0..255 a -1..1
    x = conv_bn(x, ancho_base, regularizacion_l2, kernel=3, paso=2)   # reduce a la mitad
    for filtros in [ancho_base, 2 * ancho_base, 4 * ancho_base, 8 * ancho_base]:
        x = bloque_residual(x, filtros, regularizacion_l2)
        x = capas.MaxPooling2D()(x)
    x = conv_bn(x, 8 * ancho_base, regularizacion_l2, kernel=3)
    x = capas.GlobalAveragePooling2D()(x)                              # un valor por filtro
    x = capas.Dropout(dropout)(x)
    salida = capas.Dense(numero_clases, activation="softmax")(x)
    return tf.keras.Model(entrada, salida, name=nombre)


# =====================================================================================================
# 3. MIXUP
# =====================================================================================================
def aplicar_mixup(imagenes, etiquetas, alfa: float, pesos=None):
    """Mezcla cada imagen con otra del mismo lote: x = λ·x1 + (1-λ)·x2, igual con las etiquetas (y los pesos).

    λ sale de una distribución Beta(alfa, alfa). Con alfa = 0.2 casi siempre λ está cerca de 0 o de 1
    (la imagen es casi una sola), pero a veces mezcla dos. Reduce el sobreajuste a videos concretos.
    """
    n = tf.shape(imagenes)[0]
    g1 = tf.random.gamma([n], alfa)
    g2 = tf.random.gamma([n], alfa)
    lam = g1 / (g1 + g2)                                    # Beta(alfa, alfa) a partir de dos Gamma
    pareja = tf.random.shuffle(tf.range(n))
    lam_imagen = tf.reshape(lam, [-1, 1, 1, 1])
    lam_etiqueta = tf.reshape(lam, [-1, 1])
    imagenes = lam_imagen * imagenes + (1 - lam_imagen) * tf.gather(imagenes, pareja)
    etiquetas = lam_etiqueta * etiquetas + (1 - lam_etiqueta) * tf.gather(etiquetas, pareja)
    if pesos is None:
        return imagenes, etiquetas
    return imagenes, etiquetas, lam * pesos + (1 - lam) * tf.gather(pesos, pareja)


# =====================================================================================================
# 4. OPTIMIZADOR Y TASA DE APRENDIZAJE
# =====================================================================================================
def crear_optimizador(tasa_maxima: float, pasos_totales: int, pasos_calentamiento: int,
                      fraccion_tasa_inicial: float, decaimiento_pesos: float):
    """AdamW con tasa de aprendizaje en coseno y calentamiento.

    La tasa empieza en tasa_maxima * fraccion_tasa_inicial, sube en línea recta hasta tasa_maxima durante
    pasos_calentamiento y luego baja como coseno hasta 0 al final del entrenamiento.
    """
    tasa = tf.keras.optimizers.schedules.CosineDecay(
        tasa_maxima * fraccion_tasa_inicial, decay_steps=pasos_totales,
        warmup_target=tasa_maxima, warmup_steps=pasos_calentamiento)
    return tf.keras.optimizers.AdamW(tasa, weight_decay=decaimiento_pesos)


# =====================================================================================================
# 5. PREDICCIÓN CON TTA
# =====================================================================================================
def predecir(modelo, X: np.ndarray, redimensionar, usar_tta: bool = True, tamano_lote: int = 256) -> np.ndarray:
    """Probabilidades de cada imagen. Con TTA promedia la original, el espejo y el recorte central.

    redimensionar: función que lleva un lote al tamaño de entrada de la red (capa Resizing o tf.image.resize).
    """
    resultados = []
    for inicio in range(0, len(X), tamano_lote):
        lote = X[inicio:inicio + tamano_lote]
        vistas = vistas_tta(lote) if usar_tta else [lote]
        probabilidades = [modelo(redimensionar(tf.cast(v, tf.float32)), training=False).numpy() for v in vistas]
        resultados.append(np.mean(probabilidades, axis=0))
    return np.concatenate(resultados)
