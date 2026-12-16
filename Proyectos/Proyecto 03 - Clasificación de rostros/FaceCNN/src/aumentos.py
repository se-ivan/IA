"""Aumento de datos fuerte y realista para recortes faciales (solo entrenamiento).

Objetivo: que la CNN reconozca a la persona por la forma del rostro y no por "atajos"
del video de origen (iluminación, gradación de color, nitidez, encuadre de Haar).
Todas las operaciones trabajan con imágenes float32 en rango [0, 255] y 3 canales,
así la entrada del modelo es idéntica en entrenamiento e inferencia.

Incluye:
  - Encuadre aleatorio (simula cajas de Haar más grandes/pequeñas o desplazadas)
  - Volteo horizontal y rotación leve
  - Color: brillo, contraste, saturación, tono, balance de blancos y gamma
  - Escala de grises (blanco y negro) con probabilidad p_gray
  - Desenfoque, baja resolución (rostros lejanos / pantalla), ruido y compresión JPEG
  - Oclusión parcial (random erasing: manos, micrófono, lentes)
"""
from __future__ import annotations

import math

import tensorflow as tf

_rotacion = tf.keras.layers.RandomRotation(0.06, fill_mode="reflect")


def a_gris(image: tf.Tensor) -> tf.Tensor:
    """RGB -> escala de grises replicada en 3 canales (mismo formato de entrada)."""
    gray = tf.image.rgb_to_grayscale(image)
    return tf.repeat(gray, 3, axis=-1)


def _prob(p: float) -> tf.Tensor:
    return tf.random.uniform(()) < p


def _encuadre(image: tf.Tensor, size: tuple[int, int]) -> tf.Tensor:
    # Escala 0.78-1.0 del recorte y desplazamiento dentro de la imagen
    scale = tf.random.uniform((), 0.78, 1.0)
    max_off = 1.0 - scale
    y1 = tf.random.uniform((), 0.0, max_off + 1e-6)
    x1 = tf.random.uniform((), 0.0, max_off + 1e-6)
    boxes = tf.reshape(tf.stack([y1, x1, y1 + scale, x1 + scale]), (1, 4))
    out = tf.image.crop_and_resize(image[None], boxes, [0], size, method="bilinear")
    return out[0]


def _desenfoque(image: tf.Tensor) -> tf.Tensor:
    sigma = tf.random.uniform((), 0.6, 1.8)
    radius = 3
    xs = tf.range(-radius, radius + 1, dtype=tf.float32)
    k = tf.exp(-(xs ** 2) / (2.0 * sigma ** 2))
    k = k / tf.reduce_sum(k)
    kx = tf.reshape(k, (1, -1, 1, 1)) * tf.ones((1, 1, 3, 1))
    ky = tf.reshape(k, (-1, 1, 1, 1)) * tf.ones((1, 1, 3, 1))
    x = tf.nn.depthwise_conv2d(image[None], kx, [1, 1, 1, 1], "SAME")
    x = tf.nn.depthwise_conv2d(x, ky, [1, 1, 1, 1], "SAME")
    return x[0]


def _baja_resolucion(image: tf.Tensor, size: tuple[int, int]) -> tf.Tensor:
    side = tf.random.uniform((), 24, 60, dtype=tf.int32)
    small = tf.image.resize(image, (side, side), method="area")
    return tf.image.resize(small, size, method="bilinear")


def _borrado(image: tf.Tensor, size: tuple[int, int]) -> tf.Tensor:
    h, w = size
    eh = tf.random.uniform((), int(h * 0.15), int(h * 0.40), dtype=tf.int32)
    ew = tf.random.uniform((), int(w * 0.15), int(w * 0.40), dtype=tf.int32)
    y = tf.random.uniform((), 0, h - eh, dtype=tf.int32)
    x = tf.random.uniform((), 0, w - ew, dtype=tf.int32)
    fill = tf.random.uniform((1, 1, 3), 0.0, 255.0)
    mask = tf.pad(tf.ones((eh, ew, 1)), [[y, h - y - eh], [x, w - x - ew], [0, 0]])
    return image * (1.0 - mask) + fill * mask


def aumentar(
    image: tf.Tensor, size: tuple[int, int], p_gray: float = 0.30, p_fuerte: float = 0.5
) -> tf.Tensor:
    """Aplica aumentos a una imagen float32 [0,255] de forma (H, W, 3).

    Con probabilidad p_fuerte se aplica la cadena completa (color, calidad, oclusión);
    el resto de las veces solo encuadre/espejo/rotación (+ gris). Aplicar todo a todas
    las imágenes hace la tarea tan difícil que la red no logra arrancar a aprender.
    """
    image = tf.ensure_shape(image, (*size, 3))
    fuerte = _prob(p_fuerte)
    if _prob(0.85):
        image = _encuadre(image, size)
    image = tf.image.random_flip_left_right(image)
    if _prob(0.5):
        image = _rotacion(image[None], training=True)[0]

    if fuerte:
        # --- Color e iluminación (en [0,1]) ---
        x = image / 255.0
        x = tf.image.random_brightness(x, 0.18)
        x = tf.image.random_contrast(x, 0.6, 1.45)
        if _prob(0.8):
            x = tf.image.random_saturation(x, 0.35, 1.7)
            x = tf.image.random_hue(x, 0.035)
        if _prob(0.5):  # balance de blancos (luz cálida / fría / pantalla)
            x = x * tf.random.uniform((1, 1, 3), 0.82, 1.18)
        x = tf.clip_by_value(x, 0.0, 1.0)
        if _prob(0.5):  # gamma: escenas oscuras o sobreexpuestas
            gamma = tf.exp(tf.random.uniform((), math.log(0.55), math.log(1.8)))
            x = tf.pow(x + 1e-6, gamma)
        image = tf.clip_by_value(x, 0.0, 1.0) * 255.0

    # --- Blanco y negro ---
    if _prob(p_gray):
        image = a_gris(image)

    if fuerte:
        if _prob(0.20):
            image = _desenfoque(image)
        if _prob(0.30):
            image = _baja_resolucion(image, size)
        if _prob(0.20):
            image = image + tf.random.normal(tf.shape(image), 0.0, tf.random.uniform((), 2.0, 10.0))
        image = tf.clip_by_value(image, 0.0, 255.0)
        if _prob(0.30):
            u8 = tf.cast(tf.round(image), tf.uint8)
            image = tf.cast(tf.image.random_jpeg_quality(u8, 15, 70), tf.float32)
    if fuerte and _prob(0.3):
        image = _borrado(image, size)
    return tf.ensure_shape(tf.clip_by_value(image, 0.0, 255.0), (*size, 3))
