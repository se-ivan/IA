"""Todas las constantes del proyecto en un solo lugar.

Si quieres cambiar algo del juego, de los datos o del entrenamiento
(capas, tasa de aprendizaje, profundidad del árbol, etc.), cámbialo aquí.
"""

from __future__ import annotations

import os

# ==========================================================================
# 1. JUEGO
# ==========================================================================
FPS = 45  # fotogramas por segundo

# Tamaño de referencia. En ventanas más grandes todo se escala.
ANCHO_BASE = 1280
ALTO_BASE = 800
FRACCION_PANTALLA = 0.90  # la ventana ocupa el 90 % de la pantalla
ANCHO_MINIMO_VENTANA = 640
ALTO_MINIMO_VENTANA = 480
MARGEN_VENTANA_X = 40  # espacio que se deja libre en la pantalla
MARGEN_VENTANA_Y = 80
FACTOR_ESCALA = 1.15

# Jugador (medidas en píxeles a escala 1)
JUGADOR_ANCHO = 36
JUGADOR_ALTO = 52
JUGADOR_VELOCIDAD = 6  # píxeles por fotograma
JUGADOR_VELOCIDAD_MINIMA = 3
FOTOGRAMAS_POR_CUADRO_ANIMACION = 8

# Pelotas
NUMERO_PELOTAS = 2
PELOTA_LADO = 22
PELOTA_VX_MIN = 3.5
PELOTA_VX_MAX = 7.5
PELOTA_VY_MAX = 5.0  # vy al azar entre -5 y 5
PELOTA_VY_MINIMA = 1.5  # si |vy| es menor, se usa PELOTA_VY_RESPALDO
PELOTA_VY_RESPALDO = 2.5
PELOTA_MARGEN_APARICION = 40  # píxeles desde arriba y abajo
PELOTA_X_IZQUIERDA = 0.1  # fracción del ancho donde aparece la pelota izquierda
PELOTA_X_DERECHA = 0.9

# Perseguidor (la bola roja)
PERSEGUIDOR_RADIO = 28
PERSEGUIDOR_VELOCIDAD = 2.8
PERSEGUIDOR_DISTANCIA_INICIAL = 0.35  # fracción del lado menor de la ventana

# Zona "pegado a la pared" (fracción del ancho o alto)
MARGEN_PARED = 0.08

# Texto
LETRA = "Arial"
TAMANO_LETRA = 24
TAMANO_LETRA_CHICA = 18

# Colores (R, G, B)
COLOR_BLANCO = (255, 255, 255)
COLOR_NEGRO = (0, 0, 0)
COLOR_GRIS = (200, 200, 200)
COLOR_AMARILLO = (255, 220, 120)
COLOR_PERSEGUIDOR = (220, 60, 60)
COLOR_BORDE_PERSEGUIDOR = (255, 200, 200)
COLOR_PELOTA = (160, 100, 255)
COLOR_TINTE_PELOTA_2 = (255, 120, 40, 80)  # la segunda pelota se ve más naranja
COLOR_FONDO = (30, 35, 50)
COLOR_SIN_IMAGEN = (180, 180, 180)

# ==========================================================================
# 2. ACCIONES (las 9 teclas posibles)
# ==========================================================================
ACCION_QUIETO = 0
ACCION_ARRIBA = 1
ACCION_ABAJO = 2
ACCION_IZQUIERDA = 3
ACCION_DERECHA = 4
ACCION_ARRIBA_IZQUIERDA = 5
ACCION_ARRIBA_DERECHA = 6
ACCION_ABAJO_IZQUIERDA = 7
ACCION_ABAJO_DERECHA = 8

ACCIONES = {
    ACCION_QUIETO: "quieto",
    ACCION_ARRIBA: "arriba",
    ACCION_ABAJO: "abajo",
    ACCION_IZQUIERDA: "izq",
    ACCION_DERECHA: "der",
    ACCION_ARRIBA_IZQUIERDA: "arr-izq",
    ACCION_ARRIBA_DERECHA: "arr-der",
    ACCION_ABAJO_IZQUIERDA: "aba-izq",
    ACCION_ABAJO_DERECHA: "aba-der",
}

# Acción -> (dx, dy). dx: -1 izquierda, 1 derecha. dy: -1 arriba, 1 abajo.
ACCION_A_DIRS = {
    ACCION_QUIETO: (0, 0),
    ACCION_ARRIBA: (0, -1),
    ACCION_ABAJO: (0, 1),
    ACCION_IZQUIERDA: (-1, 0),
    ACCION_DERECHA: (1, 0),
    ACCION_ARRIBA_IZQUIERDA: (-1, -1),
    ACCION_ARRIBA_DERECHA: (1, -1),
    ACCION_ABAJO_IZQUIERDA: (-1, 1),
    ACCION_ABAJO_DERECHA: (1, 1),
}
DIRS_A_ACCION = {dirs: accion for accion, dirs in ACCION_A_DIRS.items()}

# ==========================================================================
# 3. DATOS (CSV que guarda el juego)
# ==========================================================================
CARPETA_DATOS = "datos"  # aquí se guardan y se buscan las partidas

# Columnas que describen el estado del juego en cada fotograma.
COLUMNAS_ESTADO = [
    "ball1_dx", "ball1_dy", "ball1_vx", "ball1_vy",
    "ball2_dx", "ball2_dy", "ball2_vx", "ball2_vy",
    "chase_dx", "chase_dy",
    "player_x", "player_y",
]
# Todas las columnas del CSV, en orden.
COLUMNAS_CSV = COLUMNAS_ESTADO + [
    "move_dx", "move_dy", "accion", "episodio", "frame",
    "ancho", "alto", "termino_en_choque",
]

# ==========================================================================
# 4. CARACTERÍSTICAS (lo que "ve" el modelo)
# ==========================================================================
HORIZONTE_FOTOGRAMAS = 45.0  # cuánto hacia el futuro se predice una pelota (~1 s)
ESCALA_VELOCIDAD = 100.0  # las velocidades se multiplican para quedar cerca de 1
# Fotogramas futuros en que se revisa el riesgo de cada dirección.
PASOS_RIESGO = (2, 4, 6, 9, 12, 16, 20, 25)
FRACCION_TOPE_RIESGO = 0.25  # más lejos que 1/4 de la diagonal ya cuenta como seguro
# Además, el modelo ve hacia dónde se movía en el fotograma anterior (su
# "memoria"): sin eso no sabe si va de subida o de bajada en una vuelta.

# ==========================================================================
# 5. MODELOS (hiperparámetros)
# ==========================================================================
SEMILLA = 42  # para que cada entrenamiento salga igual

# --- MLP (red neuronal) ---
MLP_CAPAS_OCULTAS = (128, 64)  # neuronas por capa oculta
MLP_ACTIVACION = "relu"
MLP_OPTIMIZADOR = "adam"
MLP_TASA_APRENDIZAJE = 0.001
MLP_PENALIZACION_PESOS = 5.0  # alpha (L2): más alto = pesos más chicos, modelo más simple
MLP_TAMANO_LOTE = 512  # ejemplos por paso de entrenamiento
MLP_EPOCAS_MAXIMAS = 400
MLP_PARADA_TEMPRANA = True  # se detiene si deja de mejorar
MLP_FRACCION_VALIDACION = 0.15  # parte de los datos para decidir cuándo parar
MLP_EPOCAS_SIN_MEJORA = 15

# --- Árbol de decisión ---
ARBOL_CRITERIO = "gini"
ARBOL_PROFUNDIDAD_MAXIMA = 14
ARBOL_MUESTRAS_MINIMAS_HOJA = 10

# --- Ajuste automático ---
# Se prueba cada valor (del más simple al más flexible) y se queda el que mejor
# predice partidas que no vio. Uno más flexible solo gana si mejora más que el margen.
AJUSTE_MLP_PENALIZACION = (5.0, 1.0, 0.1, 0.001)
AJUSTE_ARBOL_MUESTRAS_HOJA = (20, 10, 5, 2)
AJUSTE_MARGEN_MINIMO = 0.005
AJUSTE_PLIEGUES = 3
# Con menos fotogramas que esto, la comparación es ruido y se usan valores fijos.
POCOS_DATOS = 3000
POCOS_DATOS_MLP_PENALIZACION = 1.0
POCOS_DATOS_ARBOL_MUESTRAS_HOJA = 20

# Los fotogramas en que cambiaste de tecla pesan más al entrenar. Si no, el
# modelo aprende a repetir siempre la dirección anterior y nunca da la vuelta.
PESO_CAMBIO_DE_TECLA = 8.0

# ==========================================================================
# 6. ENTRENAMIENTO Y VALIDACIÓN
# ==========================================================================
PLIEGUES_VALIDACION = 5
FOTOGRAMAS_POR_BLOQUE = 450  # ~10 s; la validación corta las partidas en bloques
MAXIMA_FRACCION_UNA_PARTIDA = 0.5  # si una partida pesa más, se valida por bloques
NUCLEOS_VALIDACION = -1  # -1 = todos los núcleos

# ==========================================================================
# 7. MODO AUTOMÁTICO
# ==========================================================================
# El modelo decide cada N fotogramas y mantiene la tecla entre decisiones,
# como una persona. Evita que cambie de dirección en cada fotograma (temblor).
FOTOGRAMAS_POR_DECISION = 3
# Si casi nunca empujaste contra una pared al jugar (menos de esta fracción
# del tiempo), el modelo tampoco lo hace: usa la siguiente dirección más
# probable. Empujar contra la pared no mueve al jugador y lo deja pegado.
UMBRAL_EMPUJAR_PARED = 0.02

# ==========================================================================
# 8. MODELOS GUARDADOS
# ==========================================================================
VERSION_FORMATO_MODELO = 2
CARPETA_MODELOS = "modelos"
CARPETA_VERSIONES = os.path.join(CARPETA_MODELOS, "versiones")
ARCHIVOS_MODELO = {
    "mlp": "mlp.joblib",
    "arbol": "arbol_decision.joblib",
}
NOMBRES_MODELO = {
    "mlp": "MLP",
    "arbol": "árbol de decisión",
}
