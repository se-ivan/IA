"""Convierte el estado crudo del juego en las características que usa el modelo."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from configuracion import (
    ACCION_A_DIRS,
    ACCIONES,
    ALTO_BASE,
    ANCHO_BASE,
    COLUMNAS_ESTADO,
    ESCALA_VELOCIDAD,
    FACTOR_ESCALA,
    FRACCION_TOPE_RIESGO,
    HORIZONTE_FOTOGRAMAS,
    JUGADOR_ALTO,
    JUGADOR_ANCHO,
    JUGADOR_VELOCIDAD,
    JUGADOR_VELOCIDAD_MINIMA,
    PASOS_RIESGO,
    PELOTA_LADO,
    PERSEGUIDOR_RADIO,
    PERSEGUIDOR_VELOCIDAD,
)

# Las 9 direcciones (dx, dy) en el orden de las acciones 0..8.
DIRECCIONES = np.array([ACCION_A_DIRS[a] for a in sorted(ACCION_A_DIRS)], dtype=float)

NOMBRES_PELOTA = ["dx", "dy", "vx", "vy", "dist", "acercamiento", "t_min", "dist_min"]

NOMBRES_CARACTERISTICAS = (
    [f"pelota1_{n}" for n in NOMBRES_PELOTA]
    + [f"pelota2_{n}" for n in NOMBRES_PELOTA]
    + ["persig_dx", "persig_dy", "persig_dist", "jugador_x", "jugador_y", "pared_min"]
    + [f"riesgo_pelota_{ACCIONES[a]}" for a in sorted(ACCIONES)]
    + [f"riesgo_persig_{ACCIONES[a]}" for a in sorted(ACCIONES)]
    + ["dir_anterior_x", "dir_anterior_y"]
)


# --------------------------------------------------------------------------
# Pelotas
# --------------------------------------------------------------------------
def _amenaza_pelota(dx, dy, vx, vy, ancho, alto):
    """Describe una pelota respecto al jugador, normalizado por la ventana."""
    diagonal = np.hypot(ancho, alto)
    distancia = np.hypot(dx, dy)
    # Positiva si la pelota viene hacia el jugador.
    velocidad_acercamiento = -(dx * vx + dy * vy) / np.maximum(distancia, 1.0)
    # Momento en que la pelota pasará más cerca si nadie cambia de dirección.
    rapidez_al_cuadrado = np.maximum(vx * vx + vy * vy, 1e-6)
    tiempo_mas_cerca = np.clip(-(dx * vx + dy * vy) / rapidez_al_cuadrado, 0.0, HORIZONTE_FOTOGRAMAS)
    distancia_mas_cerca = np.hypot(dx + vx * tiempo_mas_cerca, dy + vy * tiempo_mas_cerca)
    return [
        dx / ancho,
        dy / alto,
        vx / ancho * ESCALA_VELOCIDAD,
        vy / alto * ESCALA_VELOCIDAD,
        distancia / diagonal,
        velocidad_acercamiento / diagonal * ESCALA_VELOCIDAD,
        tiempo_mas_cerca / HORIZONTE_FOTOGRAMAS,
        distancia_mas_cerca / diagonal,
    ]


# --------------------------------------------------------------------------
# Riesgo por dirección
# --------------------------------------------------------------------------
# Para cada una de las 9 acciones se simula qué pasaría si el jugador la
# mantuviera unos fotogramas: las pelotas siguen su trayectoria (con rebotes)
# y el perseguidor lo sigue. Se mide la menor distancia libre a cada amenaza.
def _escala(ancho, alto):
    """La misma escala que usa el juego para tamaños y velocidades."""
    return np.maximum(1.0, np.minimum(ancho / ANCHO_BASE, alto / ALTO_BASE) * FACTOR_ESCALA)


def _rebote(x, minimo, maximo):
    """Posición con rebotes entre minimo y maximo (onda triangular)."""
    largo = np.maximum(maximo - minimo, 1.0)
    u = np.mod(x - minimo, 2 * largo)
    return minimo + np.where(u <= largo, u, 2 * largo - u)


def riesgo_por_direccion(col, ancho, alto):
    escala = _escala(ancho, alto)
    velocidad_jugador = np.maximum(JUGADOR_VELOCIDAD_MINIMA, np.floor(JUGADOR_VELOCIDAD * escala))
    medio_ancho_jugador = np.floor(JUGADOR_ANCHO * escala) / 2
    medio_alto_jugador = np.floor(JUGADOR_ALTO * escala) / 2
    radio_pelota = np.floor(PELOTA_LADO * escala) / 2
    radio_perseguidor = PERSEGUIDOR_RADIO * escala
    velocidad_perseguidor = PERSEGUIDOR_VELOCIDAD * escala
    diagonal = np.hypot(ancho, alto)

    jugador_x0, jugador_y0 = col["player_x"], col["player_y"]
    pelotas = [
        (
            jugador_x0 + col[f"ball{i}_dx"],
            jugador_y0 + col[f"ball{i}_dy"],
            col[f"ball{i}_vx"],
            col[f"ball{i}_vy"],
        )
        for i in (1, 2)
    ]
    perseguidor_x0 = jugador_x0 + col["chase_dx"]
    perseguidor_y0 = jugador_y0 + col["chase_dy"]

    n_fotogramas = len(jugador_x0)
    distancia_min_pelota = np.full((n_fotogramas, 9), np.inf)
    distancia_min_perseguidor = np.full((n_fotogramas, 9), np.inf)

    for accion, (dir_x, dir_y) in enumerate(DIRECCIONES):
        perseguidor_x, perseguidor_y = perseguidor_x0.copy(), perseguidor_y0.copy()
        paso_anterior = 0
        for paso in PASOS_RIESGO:
            jugador_x = np.clip(jugador_x0 + dir_x * velocidad_jugador * paso,
                                medio_ancho_jugador, ancho - medio_ancho_jugador)
            jugador_y = np.clip(jugador_y0 + dir_y * velocidad_jugador * paso,
                                medio_alto_jugador, alto - medio_alto_jugador)

            for pelota_x0, pelota_y0, pelota_vx, pelota_vy in pelotas:
                pelota_x = _rebote(pelota_x0 + pelota_vx * paso, radio_pelota, ancho - radio_pelota)
                pelota_y = _rebote(pelota_y0 + pelota_vy * paso, radio_pelota, alto - radio_pelota)
                hueco_x = np.maximum(np.abs(pelota_x - jugador_x) - medio_ancho_jugador, 0)
                hueco_y = np.maximum(np.abs(pelota_y - jugador_y) - medio_alto_jugador, 0)
                distancia_min_pelota[:, accion] = np.minimum(
                    distancia_min_pelota[:, accion], np.hypot(hueco_x, hueco_y) - radio_pelota
                )

            # El perseguidor avanza hacia el jugador lo que recorre en (paso - paso_anterior).
            hacia_x, hacia_y = jugador_x - perseguidor_x, jugador_y - perseguidor_y
            distancia = np.maximum(np.hypot(hacia_x, hacia_y), 1e-6)
            avance = np.minimum(velocidad_perseguidor * (paso - paso_anterior), distancia)
            perseguidor_x = perseguidor_x + hacia_x / distancia * avance
            perseguidor_y = perseguidor_y + hacia_y / distancia * avance
            paso_anterior = paso

            hueco_x = np.maximum(np.abs(perseguidor_x - jugador_x) - medio_ancho_jugador, 0)
            hueco_y = np.maximum(np.abs(perseguidor_y - jugador_y) - medio_alto_jugador, 0)
            distancia_min_perseguidor[:, accion] = np.minimum(
                distancia_min_perseguidor[:, accion], np.hypot(hueco_x, hueco_y) - radio_perseguidor
            )

    # Más allá del tope, "seguro" es igual de seguro.
    tope = diagonal * FRACCION_TOPE_RIESGO
    tope = tope[:, None] if np.ndim(diagonal) else tope
    normalizador = tope / FRACCION_TOPE_RIESGO
    return (
        np.minimum(distancia_min_pelota, tope) / normalizador,
        np.minimum(distancia_min_perseguidor, tope) / normalizador,
    )


def empuja_contra_pared(x, y, dx, dy, ancho, alto):
    """True donde la dirección (dx, dy) va contra una pared que el jugador ya toca."""
    escala = _escala(ancho, alto)
    medio_ancho_jugador = np.floor(JUGADOR_ANCHO * escala) / 2
    medio_alto_jugador = np.floor(JUGADOR_ALTO * escala) / 2
    return (
        ((dx < 0) & (x <= medio_ancho_jugador + 1))
        | ((dx > 0) & (x >= ancho - medio_ancho_jugador - 1))
        | ((dy < 0) & (y <= medio_alto_jugador + 1))
        | ((dy > 0) & (y >= alto - medio_alto_jugador - 1))
    )


# --------------------------------------------------------------------------
# Todas las características
# --------------------------------------------------------------------------
def calcular_caracteristicas(
    datos: Mapping[str, Any], ancho: Any, alto: Any, direccion_anterior: Any = (0, 0)
) -> np.ndarray:
    """Convierte columnas crudas en la matriz de características del modelo.

    ``datos`` puede ser un DataFrame, un dict de arreglos o un dict de números
    (un solo fotograma). ``ancho`` y ``alto`` pueden ser escalares o arreglos.
    ``direccion_anterior`` es (dx, dy) del fotograma anterior, o un arreglo n x 2.
    """
    col = {k: np.atleast_1d(np.asarray(datos[k], dtype=float)) for k in COLUMNAS_ESTADO}
    ancho = np.asarray(ancho, dtype=float)
    alto = np.asarray(alto, dtype=float)

    pelota1 = np.column_stack(_amenaza_pelota(
        col["ball1_dx"], col["ball1_dy"], col["ball1_vx"], col["ball1_vy"], ancho, alto
    ))
    pelota2 = np.column_stack(_amenaza_pelota(
        col["ball2_dx"], col["ball2_dy"], col["ball2_vx"], col["ball2_vy"], ancho, alto
    ))

    diagonal = np.hypot(ancho, alto)
    jugador_x = col["player_x"] / ancho
    jugador_y = col["player_y"] / alto
    distancia_pared = np.minimum.reduce([jugador_x, 1 - jugador_x, jugador_y, 1 - jugador_y])
    perseguidor_y_jugador = np.column_stack([
        col["chase_dx"] / ancho,
        col["chase_dy"] / alto,
        np.hypot(col["chase_dx"], col["chase_dy"]) / diagonal,
        jugador_x,
        jugador_y,
        distancia_pared,
    ])

    n_fotogramas = len(col["player_x"])
    ancho_por_fila = np.broadcast_to(ancho, (n_fotogramas,)).astype(float)
    alto_por_fila = np.broadcast_to(alto, (n_fotogramas,)).astype(float)
    riesgo_pelota, riesgo_perseguidor = riesgo_por_direccion(col, ancho_por_fila, alto_por_fila)
    anterior = np.broadcast_to(np.asarray(direccion_anterior, dtype=float), (n_fotogramas, 2))
    return np.hstack([pelota1, pelota2, perseguidor_y_jugador, riesgo_pelota, riesgo_perseguidor, anterior])
