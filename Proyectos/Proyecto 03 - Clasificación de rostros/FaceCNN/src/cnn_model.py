"""Arquitectura CNN clasificación de rostros.
  - Convoluciones 3x3 con padding='same' y regularización L2
  - BatchNormalization (momentum=0.9) + activación LeakyReLU(0.1)
  - 4 bloques progresivos (32 -> 64 -> 128 -> 256 filtros) con DOS convoluciones
    por bloque antes de cada MaxPooling2D(2x2) (más capacidad para rasgos faciales)
  - GlobalAveragePooling2D + Dropout + Dense + salida Softmax multiclase
    (sin colocar Dropout antes de BatchNormalization para evitar variance shift)
Todos los pesos se inicializan desde cero (sin transfer learning).

"""
from __future__ import annotations

import tensorflow as tf

IMAGE_SIZE: tuple[int, int] = (96, 96)


def _conv_bn_act(x, filters: int, name: str, reg, leaky_slope: float):
    x = tf.keras.layers.Conv2D(
        filters, (3, 3), padding="same", use_bias=False,
        kernel_regularizer=reg, name=f"{name}_conv",
    )(x)
    x = tf.keras.layers.BatchNormalization(momentum=0.9, name=f"{name}_bn")(x)
    return tf.keras.layers.LeakyReLU(negative_slope=leaky_slope, name=f"{name}_lrelu")(x)


def build_face_cnn(
    num_classes: int,
    image_size: tuple[int, int] = IMAGE_SIZE,
    leaky_slope: float = 0.1,
    l2_weight: float = 1e-4,
    filters: tuple[int, ...] = (32, 64, 128, 256),
    dense_units: int = 128,
) -> tf.keras.Model:
    """Construye una CNN propia desde cero en TensorFlow/Keras."""
    reg = tf.keras.regularizers.l2(l2_weight)
    inputs = tf.keras.Input(shape=(*image_size, 3), name="rostro_rgb")

    # Normalización [0, 255] -> [0, 1] (equivalente a X / 255.0 en CNN.ipynb)
    x = tf.keras.layers.Rescaling(1.0 / 255.0, name="normalizacion")(inputs)

    for block_idx, f in enumerate(filters, start=1):
        x = _conv_bn_act(x, f, f"b{block_idx}_1", reg, leaky_slope)
        x = _conv_bn_act(x, f, f"b{block_idx}_2", reg, leaky_slope)
        x = tf.keras.layers.MaxPooling2D((2, 2), padding="same", name=f"b{block_idx}_pool")(x)

    # Resumen espacial + clasificador denso con Dropout + Softmax
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = tf.keras.layers.Dropout(0.35, name="head_drop1")(x)
    x = tf.keras.layers.Dense(dense_units, kernel_regularizer=reg, name="dense_160")(x)
    x = tf.keras.layers.LeakyReLU(negative_slope=leaky_slope, name="dense_lrelu")(x)
    x = tf.keras.layers.Dropout(0.40, name="head_drop2")(x)

    outputs = tf.keras.layers.Dense(
        num_classes, activation="softmax", name="probabilidades"
    )(x)
    return tf.keras.Model(
        inputs=inputs, outputs=outputs, name=f"face_cnn_{num_classes}_clases"
    )
