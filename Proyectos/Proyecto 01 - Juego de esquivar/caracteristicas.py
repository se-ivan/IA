from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

# Columnas crudas que escribe el juego (ancho y alto se añadieron en la v2).
COLUMNAS_CRUDAS = [
    "ball1_dx",
    "ball1_dy",
    "ball1_vx",
    "ball1_vy",
    "ball2_dx",
    "ball2_dy",
    "ball2_vx",
    "ball2_vy",
    "chase_dx",
    "chase_dy",
    "player_x",
    "player_y",
]

ACCIONES = {
    0: "quieto",
    1: "arriba",
    2: "abajo",
    3: "izq",
    4: "der",
    5: "arr-izq",
    6: "arr-der",
    7: "aba-izq",
    8: "aba-der",
}

ACCION_A_DIRS = {
    0: (0, 0),
    1: (0, -1),
    2: (0, 1),
    3: (-1, 0),
    4: (1, 0),
    5: (-1, -1),
    6: (1, -1),
    7: (-1, 1),
    8: (1, 1),
}
DIRS_A_ACCION = {dirs: accion for accion, dirs in ACCION_A_DIRS.items()}

# Horizonte (en fotogramas) para predecir por dónde pasará una pelota.
HORIZONTE = 45.0  # ~1 segundo a 45 FPS


def _amenaza_pelota(dx, dy, vx, vy, ancho, alto):
    """Describe una pelota respecto al jugador, normalizado por la ventana."""
    diag = np.hypot(ancho, alto)
    dist = np.hypot(dx, dy)
    # Velocidad de acercamiento: positiva si la pelota viene hacia el jugador.
    acercamiento = -(dx * vx + dy * vy) / np.maximum(dist, 1.0)
    # Momento de máximo acercamiento, si nadie cambia de dirección.
    v2 = np.maximum(vx * vx + vy * vy, 1e-6)
    t_min = np.clip(-(dx * vx + dy * vy) / v2, 0.0, HORIZONTE)
    dist_min = np.hypot(dx + vx * t_min, dy + vy * t_min)
    return [
        dx / ancho,
        dy / alto,
        vx / ancho * 100.0,
        vy / alto * 100.0,
        dist / diag,
        acercamiento / diag * 100.0,
        t_min / HORIZONTE,
        dist_min / diag,
    ]


NOMBRES_PELOTA = [
    "dx",
    "dy",
    "vx",
    "vy",
    "dist",
    "acercamiento",
    "t_min",
    "dist_min",
]

# --- Riesgo por dirección -------------------------------------------------
# Para cada una de las 9 acciones se simula qué pasaría si el jugador la
# mantuviera los próximos fotogramas: las pelotas siguen su trayectoria (con
# rebotes) y el perseguidor lo sigue. Se mide la menor distancia libre a una
# pelota y al perseguidor. Así el modelo "ve" qué direcciones son peligrosas,
# en especial con las pelotas pequeñas y rápidas, que son difíciles de
# deducir solo con posiciones y velocidades.
PASOS_RIESGO = (2, 4, 6, 9, 12, 16, 20, 25)
DIRECCIONES = np.array([ACCION_A_DIRS[a] for a in sorted(ACCION_A_DIRS)], dtype=float)


def _escala(ancho, alto):
    # Igual que en Juego.__init__: tamaños y velocidades dependen de la ventana.
    return np.maximum(1.0, np.minimum(ancho / 1280.0, alto / 800.0) * 1.15)


def _rebote(x, lo, hi):
    """Posición con rebotes entre lo y hi (onda triangular)."""
    largo = np.maximum(hi - lo, 1.0)
    u = np.mod(x - lo, 2 * largo)
    return lo + np.where(u <= largo, u, 2 * largo - u)


def riesgo_por_direccion(col, ancho, alto):
    escala = _escala(ancho, alto)
    vel = np.maximum(3, np.floor(6 * escala))
    pw = np.floor(36 * escala) / 2
    ph = np.floor(52 * escala) / 2
    rb = np.floor(22 * escala) / 2
    rc = 28 * escala
    vc = 2.8 * escala
    diag = np.hypot(ancho, alto)
    px0, py0 = col["player_x"], col["player_y"]
    pelotas = [
        (px0 + col[f"ball{i}_dx"], py0 + col[f"ball{i}_dy"], col[f"ball{i}_vx"], col[f"ball{i}_vy"])
        for i in (1, 2)
    ]
    cx0, cy0 = px0 + col["chase_dx"], py0 + col["chase_dy"]
    n = len(px0)
    min_pelota = np.full((n, 9), np.inf)
    min_persig = np.full((n, 9), np.inf)
    for a, (dx, dy) in enumerate(DIRECCIONES):
        cx, cy = cx0.copy(), cy0.copy()
        t_prev = 0
        for t in PASOS_RIESGO:
            px = np.clip(px0 + dx * vel * t, pw, ancho - pw)
            py = np.clip(py0 + dy * vel * t, ph, alto - ph)
            for bx0, by0, vx, vy in pelotas:
                bx = _rebote(bx0 + vx * t, rb, ancho - rb)
                by = _rebote(by0 + vy * t, rb, alto - rb)
                hx = np.maximum(np.abs(bx - px) - pw, 0)
                hy = np.maximum(np.abs(by - py) - ph, 0)
                min_pelota[:, a] = np.minimum(min_pelota[:, a], np.hypot(hx, hy) - rb)
            # El perseguidor avanza hacia el jugador (t - t_prev) pasos.
            ddx, ddy = px - cx, py - cy
            d = np.maximum(np.hypot(ddx, ddy), 1e-6)
            paso = np.minimum(vc * (t - t_prev), d)
            cx, cy = cx + ddx / d * paso, cy + ddy / d * paso
            t_prev = t
            hx = np.maximum(np.abs(cx - px) - pw, 0)
            hy = np.maximum(np.abs(cy - py) - ph, 0)
            min_persig[:, a] = np.minimum(min_persig[:, a], np.hypot(hx, hy) - rc)
    # Recortamos: más allá de 1/4 de la diagonal, "seguro" es igual de seguro.
    tope = (diag / 4)[:, None] if np.ndim(diag) else diag / 4
    return (
        np.minimum(min_pelota, tope) / (tope * 4),
        np.minimum(min_persig, tope) / (tope * 4),
    )


NOMBRES_CARACTERISTICAS = (
    [f"pelota1_{n}" for n in NOMBRES_PELOTA]
    + [f"pelota2_{n}" for n in NOMBRES_PELOTA]
    + [
        "persig_dx",
        "persig_dy",
        "persig_dist",
        "jugador_x",
        "jugador_y",
        "pared_min",
    ]
    + [f"riesgo_pelota_{ACCIONES[a]}" for a in sorted(ACCIONES)]
    + [f"riesgo_persig_{ACCIONES[a]}" for a in sorted(ACCIONES)]
)


def calcular_caracteristicas(
    datos: Mapping[str, Any], ancho: Any, alto: Any
) -> np.ndarray:
    """Convierte columnas crudas en la matriz de características del modelo.

    ``datos`` puede ser un DataFrame, un dict de arreglos o un dict de números
    (un solo fotograma). ``ancho`` y ``alto`` pueden ser escalares o arreglos.
    """
    col = {k: np.atleast_1d(np.asarray(datos[k], dtype=float)) for k in COLUMNAS_CRUDAS}
    ancho = np.asarray(ancho, dtype=float)
    alto = np.asarray(alto, dtype=float)

    p1 = _amenaza_pelota(
        col["ball1_dx"], col["ball1_dy"], col["ball1_vx"], col["ball1_vy"], ancho, alto
    )
    p2 = _amenaza_pelota(
        col["ball2_dx"], col["ball2_dy"], col["ball2_vx"], col["ball2_vy"], ancho, alto
    )
    p1 = np.column_stack(p1)
    p2 = np.column_stack(p2)

    diag = np.hypot(ancho, alto)
    jx = col["player_x"] / ancho
    jy = col["player_y"] / alto
    pared_min = np.minimum.reduce([jx, 1 - jx, jy, 1 - jy])
    resto = np.column_stack(
        [
            col["chase_dx"] / ancho,
            col["chase_dy"] / alto,
            np.hypot(col["chase_dx"], col["chase_dy"]) / diag,
            jx,
            jy,
            pared_min,
        ]
    )
    n = len(col["player_x"])
    ancho_n = np.broadcast_to(ancho, (n,)).astype(float)
    alto_n = np.broadcast_to(alto, (n,)).astype(float)
    r_pelota, r_persig = riesgo_por_direccion(col, ancho_n, alto_n)
    return np.hstack([p1, p2, resto, r_pelota, r_persig])


class ModeloFactorizado:
    """Predice el movimiento horizontal y el vertical por separado.

    En vez de un clasificador de 9 acciones, entrena uno para ``move_dx``
    (izq / nada / der) y otro para ``move_dy`` (arriba / nada / abajo) y los
    combina. Así las diagonales, que casi nunca aparecen en los datos, se
    aprenden a partir de sus componentes horizontales y verticales.
    """

    def __init__(self, base: Any) -> None:
        self.base = base

    def fit(self, X: Sequence, y: Sequence[int]) -> "ModeloFactorizado":
        from sklearn.base import clone

        y = np.asarray(y)
        dx = np.array([ACCION_A_DIRS[int(a)][0] for a in y])
        dy = np.array([ACCION_A_DIRS[int(a)][1] for a in y])
        self.modelo_dx_ = clone(self.base).fit(X, dx)
        self.modelo_dy_ = clone(self.base).fit(X, dy)
        self.classes_ = np.array(sorted(ACCIONES))
        return self

    def predict(self, X: Sequence) -> np.ndarray:
        dx = self.modelo_dx_.predict(X)
        dy = self.modelo_dy_.predict(X)
        return np.array([DIRS_A_ACCION[(int(a), int(b))] for a, b in zip(dx, dy)])

    def get_params(self, deep: bool = True) -> dict:
        return {"base": self.base}

    def set_params(self, **params: Any) -> "ModeloFactorizado":
        for k, v in params.items():
            setattr(self, k, v)
        return self
