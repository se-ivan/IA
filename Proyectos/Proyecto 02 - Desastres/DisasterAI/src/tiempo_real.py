"""Detección de desastres en tiempo real: reproduce un video y muestra encima lo que detecta la CNN.

Abre una ventana que reproduce el video (o la cámara) a su velocidad normal. Mientras avanza:
  - cada 0.1 s compara colores con el frame anterior para detectar cortes de escena, y mide la vibración
    de la cámara (correlación de fase), igual que src/analizar_video.py;
  - cada 0.5 s clasifica el frame con la CNN (TTA: original, espejo y recorte al centro);
  - la etiqueta grande es el promedio de la escena actual (se reinicia en cada corte), y abajo se ven
    las barras de probabilidad de cada clase;
  - si en los últimos 2 s la mayoría (60%) de las mediciones muestran sacudida fuerte de la cámara,
    la escena se marca terremoto (el panel de vibración está oculto; se ve con --ver-vibracion).

A diferencia de analizar_video.py, solo usa lo que ya pasó (no ve el resto de la escena), así que al
inicio de cada escena la etiqueta puede cambiar unos segundos hasta estabilizarse.

Uso:
  .venv311/bin/python src/tiempo_real.py "ruta/al/video.mp4"
  .venv311/bin/python src/tiempo_real.py 0                                # cámara de la computadora
  .venv311/bin/python src/tiempo_real.py video.mp4 --guardar reports/en_vivo.mp4
  .venv311/bin/python src/tiempo_real.py video.mp4 --modelo models/cnn_mejorada.keras

Teclas: espacio = pausa | d o -> = adelantar 5 s | a o <- = regresar 5 s | s = guardar captura | q o Esc = salir
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # menos mensajes de TensorFlow en la terminal
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont

import comun
from comun import (CARPETA_MODELOS, CARPETA_REPORTES, CLASES_4, NOMBRES_4, SIN_ACENTO, a_gris, frame_a_entrada,
                   histograma_color, quitar_bordes, vistas_tta)

# =====================================================================================================
# 1. CONFIGURACIÓN
# =====================================================================================================
# --- Modelo ---
MODELO_POR_DEFECTO = CARPETA_MODELOS / "cnn_7clases.keras"   # si no existe, el de 4 clases
if not MODELO_POR_DEFECTO.exists():
    MODELO_POR_DEFECTO = CARPETA_MODELOS / "cnn_mejorada.keras"
CLASES = CLASES_4                                           # si el modelo no trae su .json
NOMBRES = dict(zip(CLASES_4, NOMBRES_4))
CLASE_OCULTA = "deslave"                                    # no se muestra ni se elige (salvo --con-deslave)

# --- Detección: los umbrales están en src/comun.py (sección 5), compartidos con analizar_video.py ---

# --- Ventana ---
ANCHO_VENTANA = 960                   # ancho en píxeles (se puede cambiar con --ancho)
ALTO_MAXIMO_VENTANA = 720
SEGUNDOS_SALTO = 5                    # cuánto adelantan o regresan las teclas a / d
REDIBUJAR_SI_ATRASADO_S = 0.25        # si la computadora va atrasada, se dibuja como máximo cada 0.25 s
SEGUNDOS_PANTALLA_FINAL = 15          # al terminar, el último frame se queda en pantalla este tiempo
CARPETA_CAPTURAS = CARPETA_REPORTES / "capturas"
TECLAS_REGRESAR = {ord("a"), 2424832, 65361, 63234}         # 'a' y flecha izquierda (Windows, Linux, Mac)
TECLAS_ADELANTAR = {ord("d"), 2555904, 65363, 63235}        # 'd' y flecha derecha
TECLAS_SALIR = {ord("q"), 27}                                # 'q' y Esc

# --- Dibujo ---
OSCURECIMIENTO = 0.55                 # qué tanto se oscurece el fondo detrás de los paneles
ALTO_BARRA_SUPERIOR = 74
ALTO_FILA_CLASE = 21                  # alto de cada fila del panel de probabilidades
ANCHO_BARRA_CLASE = 140
COLORES_VENTANA = {"terremoto": (60, 60, 230), "inundación": (230, 140, 40), "tornado": (170, 170, 170),
                   "tornado/huracán": (170, 170, 170), "incendio": (0, 150, 255), "deslave": (60, 110, 170),
                   "sin desastre": (100, 210, 100), "tsunami": (200, 90, 20)}   # BGR, más claros que en el video
BLANCO_TEXTO = (225, 225, 225)
NOMBRES_FUENTE = ["Arial.ttf", "DejaVuSans.ttf", "arial.ttf", "Helvetica.ttc"]
NOMBRES_FUENTE_NEGRITA = ["Arial Bold.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf"]
CARPETAS_FUENTES = ["/System/Library/Fonts/Supplemental", "/System/Library/Fonts", "/Library/Fonts",
                    "/usr/share/fonts/truetype/dejavu", "C:/Windows/Fonts"]


def leer_opciones():
    ap = argparse.ArgumentParser(description="Detección de desastres en tiempo real sobre un video o la cámara")
    ap.add_argument("video", help="ruta del video, o un número (0, 1...) para usar una cámara")
    ap.add_argument("--modelo", default=str(MODELO_POR_DEFECTO))
    ap.add_argument("--fps-cnn", type=float, default=comun.FPS_CNN, help="veces por segundo que se clasifica un frame")
    ap.add_argument("--fps-mov", type=float, default=comun.FPS_MOVIMIENTO,
                    help="veces por segundo que se miden cortes y vibración")
    ap.add_argument("--umbral-corte", type=float, default=comun.UMBRAL_CORTE)
    ap.add_argument("--umbral-confianza", type=float, default=comun.UMBRAL_CONFIANZA)
    ap.add_argument("--umbral-vibracion", type=float, default=comun.UMBRAL_VIBRACION_PX)
    ap.add_argument("--ventana-vibracion", type=float, default=comun.VENTANA_VIBRACION_S,
                    help="segundos de la ventana para medir el temblor")
    ap.add_argument("--fraccion-vibracion", type=float, default=comun.FRACCION_VIBRACION,
                    help="fracción de la ventana con sacudida >= umbral para marcar terremoto")
    ap.add_argument("--ver-vibracion", action="store_true", help="muestra el panel de vibración de la cámara")
    ap.add_argument("--ancho", type=int, default=ANCHO_VENTANA, help="ancho de la ventana en píxeles")
    ap.add_argument("--velocidad", type=float, default=1.0, help="1 = velocidad normal, 2 = el doble")
    ap.add_argument("--guardar", default=None, help="guarda lo que se ve en un .mp4")
    ap.add_argument("--sin-ventana", action="store_true", help="no abre ventana y procesa lo más rápido posible")
    ap.add_argument("--con-deslave", action="store_true",
                    help="muestra también la clase deslave (por defecto se oculta y nunca se elige)")
    return ap.parse_args()


opciones = leer_opciones()
FPS_CNN = opciones.fps_cnn
FPS_MOVIMIENTO = opciones.fps_mov
UMBRAL_CORTE = opciones.umbral_corte
UMBRAL_CONFIANZA = opciones.umbral_confianza
UMBRAL_VIBRACION_PX = opciones.umbral_vibracion
VENTANA_VIBRACION_S = opciones.ventana_vibracion
FRACCION_VIBRACION = opciones.fraccion_vibracion
ANCHO_VENTANA = opciones.ancho
VELOCIDAD = opciones.velocidad
MEDICIONES_VENTANA = max(1, int(round(VENTANA_VIBRACION_S * FPS_MOVIMIENTO)))   # 2 s x 10 = 20 mediciones
MEDICIONES_MEDIANA = int(FPS_MOVIMIENTO)                                          # vibración mostrada: mediana 1 s

# =====================================================================================================
# 2. MODELO
# =====================================================================================================
modelo = tf.keras.models.load_model(opciones.modelo)
ALTO_ENTRADA, ANCHO_ENTRADA = modelo.input_shape[1:3]
archivo_clases = Path(opciones.modelo).with_suffix(".json")
if archivo_clases.exists():
    info = json.loads(archivo_clases.read_text())
    CLASES = info["classes"]
    NOMBRES = dict(zip(info["classes"], info["nombres"]))
assert modelo.output_shape[-1] == len(CLASES), "el número de clases del modelo no coincide"
# La clase oculta (deslave) no se muestra: se quita su probabilidad y se reparte entre las demás clases
# (el orden entre las otras no cambia).
INDICES_VISIBLES = [k for k, c in enumerate(CLASES) if opciones.con_deslave or NOMBRES[c] != CLASE_OCULTA]
ETIQUETAS = [NOMBRES[CLASES[k]] for k in INDICES_VISIBLES]
print(f"Modelo {Path(opciones.modelo).name}: {', '.join(ETIQUETAS)}", flush=True)


def predecir(frame_bgr: np.ndarray) -> np.ndarray:
    """Probabilidades de las clases visibles para un frame, con TTA (igual que evaluar.py y analizar_video.py)."""
    x = frame_a_entrada(quitar_bordes(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))).astype(np.float32)
    vistas = [v[0] for v in vistas_tta(x[None])]
    lote = tf.stack([tf.image.resize(v, (ALTO_ENTRADA, ANCHO_ENTRADA)) for v in vistas])
    p = modelo(lote, training=False).numpy().mean(axis=0)[INDICES_VISIBLES]
    return p / p.sum()


predecir(np.zeros((360, 640, 3), np.uint8))  # la primera llamada es lenta; se hace antes de reproducir


# =====================================================================================================
# 3. DETECTOR (solo usa lo que ya pasó)
# =====================================================================================================
class Detector:
    """Lleva el estado de la escena actual: suma de probabilidades de la CNN, sacudida de cámara y cortes."""

    def __init__(self):
        self.ventana_hanning = cv2.createHanningWindow(comun.TAMANO_GRIS, cv2.CV_32F)
        self.escenas = []          # (inicio, fin, etiqueta, motivo) de las escenas ya cerradas
        self.p_frame = None        # probabilidades del último frame clasificado
        self.ultima_cnn = None     # (t, probabilidades) de la última vez que se usó la CNN
        self.reiniciar(0.0)

    def reiniciar(self, t: float, escena_nueva: bool = True):
        """Olvida el frame anterior (tras un salto o al empezar) y abre una escena nueva en t."""
        self.anterior = None               # (gris, histograma, desplazamiento) del último paso
        self.corte_pendiente = None        # corte candidato que se confirma en el paso siguiente
        self.diferencia_anterior = 0.0
        self.sacudidas = deque([0.0] * MEDICIONES_MEDIANA, maxlen=MEDICIONES_MEDIANA)
        self.ignorar_sacudida_hasta = t + comun.IGNORAR_TRAS_CORTE_S
        if escena_nueva:
            self.abrir_escena(t)

    def abrir_escena(self, t: float):
        self.inicio = t
        self.suma = np.zeros(len(ETIQUETAS))
        self.n = 0                                           # frames clasificados en la escena
        self.fuertes = deque(maxlen=MEDICIONES_VENTANA)      # True si la sacudida de esa medición pasó el umbral
        self.fraccion = 0.0                                  # fracción de la ventana con sacudida fuerte
        self.segundos_temblor = 0.0                          # segundos de la escena con temblor detectado
        self.ultimo_corte = t

    def decision(self):
        """Etiqueta de la escena actual, con la misma regla que analizar_video.py."""
        if self.segundos_temblor > 0:
            return "terremoto", True, "sacudida de la cámara"
        if self.n == 0:
            return None, False, "analizando…"
        prob = self.suma / self.n
        confianza = float(prob.max())
        seguro = confianza >= UMBRAL_CONFIANZA
        motivo = f"CNN, promedio de {self.n} frames" + ("" if seguro else f"; poco seguro ({confianza:.2f})")
        return ETIQUETAS[int(prob.argmax())], seguro, motivo

    def cerrar_escena(self, fin: float):
        etiqueta, _, motivo = self.decision()
        if fin - self.inicio > 0.05:
            fila = (self.inicio, fin, etiqueta or "?", motivo)
            self.escenas.append(fila)
            print(f"  {fila[0]:6.1f}–{fila[1]:6.1f} s  {fila[2]:15s} ({fila[3]})", flush=True)

    def paso(self, frame_bgr: np.ndarray, t: float, con_cnn: bool):
        """Un paso de 0.1 s: cortes de escena, vibración y (cada 0.5 s) la CNN."""
        gris = a_gris(frame_bgr).astype(np.float32)
        hist = histograma_color(frame_bgr)
        sacudida, desplazamiento = 0.0, (0.0, 0.0)
        if self.anterior is not None:
            gris_ant, hist_ant, desp_ant = self.anterior
            correlacion = cv2.compareHist(hist_ant, hist, cv2.HISTCMP_CORREL)
            diferencia = float(np.abs(gris - gris_ant).mean())
            # Un corte "de pico" se confirma un paso después: la diferencia debe ser el doble que la de
            # antes y la de después (si sigue alta es movimiento rápido, no un corte).
            if self.corte_pendiente is not None:
                t_corte, dif_corte, dif_antes = self.corte_pendiente
                if (dif_corte > comun.PICO_DIFERENCIA
                        and dif_corte > comun.PICO_VECES_VECINOS * max(dif_antes, diferencia)):
                    self.cortar(t_corte)
                self.corte_pendiente = None
            if correlacion < UMBRAL_CORTE:
                self.cortar(t)
            else:
                self.corte_pendiente = (t, diferencia, self.diferencia_anterior)
            self.diferencia_anterior = diferencia
            (dx, dy), _ = cv2.phaseCorrelate(gris_ant, gris, self.ventana_hanning)
            desplazamiento = (dx, dy)
            sacudida = float(np.hypot(dx - desp_ant[0], dy - desp_ant[1]))
        self.anterior = (gris, hist, desplazamiento)
        if t < self.ignorar_sacudida_hasta:
            sacudida = 0.0
        self.sacudidas.append(sacudida)
        self.vibracion = float(np.median(self.sacudidas))
        # Temblor: la mayoría de las mediciones de los últimos 2 s con sacudida fuerte. No se pide una racha
        # sin cortes porque en un sismo la imagen se barre o se congela por momentos y la racha se reiniciaba.
        self.fuertes.append(sacudida >= UMBRAL_VIBRACION_PX)
        self.fraccion = float(np.mean(self.fuertes)) if len(self.fuertes) >= MEDICIONES_VENTANA // 2 else 0.0
        if self.fraccion >= FRACCION_VIBRACION:
            self.segundos_temblor += 1 / FPS_MOVIMIENTO
        if con_cnn:
            self.p_frame = predecir(frame_bgr)
            self.suma += self.p_frame
            self.n += 1
            self.ultima_cnn = (t, self.p_frame)

    def cortar(self, t: float):
        if t - self.ultimo_corte < comun.SEPARACION_MIN_CORTES_S:   # se juntan cortes muy cercanos
            return
        # Un corte "de pico" se confirma 0.1 s tarde: si la CNN ya clasificó ese frame, pasa a la escena nueva.
        mover = self.ultima_cnn is not None and self.ultima_cnn[0] >= t and self.n > 0
        if mover:
            self.suma -= self.ultima_cnn[1]
            self.n -= 1
        self.cerrar_escena(t)
        self.abrir_escena(t)
        if mover:
            self.suma += self.ultima_cnn[1]
            self.n += 1
        self.ignorar_sacudida_hasta = t + comun.IGNORAR_TRAS_CORTE_S
        self.sacudidas.extend([0.0] * self.sacudidas.maxlen)


# =====================================================================================================
# 4. DIBUJO
# =====================================================================================================
FUENTES = {}


def fuente(tamano: int, negrita: bool = False):
    """Busca una fuente con acentos en el sistema (Arial en Mac/Windows, DejaVu en Linux). None si no hay."""
    if (tamano, negrita) not in FUENTES:
        FUENTES[(tamano, negrita)] = None
        for nombre in (NOMBRES_FUENTE_NEGRITA if negrita else []) + NOMBRES_FUENTE:
            ruta = next((Path(c, nombre) for c in CARPETAS_FUENTES if Path(c, nombre).exists()), None)
            if ruta:
                FUENTES[(tamano, negrita)] = ImageFont.truetype(str(ruta), tamano)
                break
    return FUENTES[(tamano, negrita)]


def escribir(imagen, textos):
    """Dibuja todos los textos de una vez. Con PIL si hay fuente (con acentos), si no con OpenCV.

    textos: lista de (x, y, texto, tamaño, color BGR, negrita).
    """
    if fuente(16) is None:
        for x, y, texto, tamano, color, negrita in textos:
            cv2.putText(imagen, texto.translate(SIN_ACENTO), (x, y + tamano), cv2.FONT_HERSHEY_SIMPLEX, tamano / 30,
                        color, 2 if negrita else 1, cv2.LINE_AA)
        return imagen
    pil = Image.fromarray(cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB))
    lienzo = ImageDraw.Draw(pil)
    for x, y, texto, tamano, color, negrita in textos:
        lienzo.text((x, y), texto, font=fuente(tamano, negrita), fill=color[::-1])
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def oscurecer(imagen, x0, y0, x1, y1):
    imagen[y0:y1, x0:x1] = (imagen[y0:y1, x0:x1] * (1 - OSCURECIMIENTO)).astype(np.uint8)


def dibujar(frame, detector: Detector, t: float, duracion: float | None, en_pausa: bool):
    alto, ancho = frame.shape[:2]
    textos = []
    etiqueta, seguro, motivo = detector.decision()
    color = COLORES_VENTANA.get(etiqueta, (230, 230, 230))

    # Barra superior: decisión de la escena
    oscurecer(frame, 0, 0, ancho, ALTO_BARRA_SUPERIOR)
    titulo = (etiqueta or "analizando…").upper() + ("" if seguro or etiqueta is None else "  (poco seguro)")
    textos.append((14, 6, titulo, 32, color, True))
    linea2 = f"Escena desde {detector.inicio:.1f} s · {motivo}"
    if detector.p_frame is not None:
        k = int(detector.p_frame.argmax())
        linea2 = f"Frame actual: {ETIQUETAS[k]} {detector.p_frame[k]:.0%}   ·   " + linea2
    textos.append((14, 46, linea2, 15, BLANCO_TEXTO, False))
    reloj = f"{t:5.1f} s" + (f" / {duracion:.1f} s" if duracion else "")
    textos.append((ancho - 150, 10, reloj, 16, BLANCO_TEXTO, False))

    # Panel inferior izquierdo: probabilidad promedio de la escena (barra) y del frame actual (raya blanca)
    x0, y0 = 10, alto - 12 - ALTO_FILA_CLASE * len(ETIQUETAS) - 24
    oscurecer(frame, x0, y0, x0 + 340, alto - 8)
    textos.append((x0 + 8, y0 + 4, "Probabilidad en la escena", 14, (230, 230, 230), True))
    prob = detector.suma / detector.n if detector.n else np.zeros(len(ETIQUETAS))
    for i, nombre in enumerate(ETIQUETAS):
        y = y0 + 26 + i * ALTO_FILA_CLASE
        textos.append((x0 + 8, y, nombre, 14, (235, 235, 235), False))
        bx = x0 + 145
        cv2.rectangle(frame, (bx, y + 3), (bx + ANCHO_BARRA_CLASE, y + 15), (70, 70, 70), -1)
        cv2.rectangle(frame, (bx, y + 3), (bx + int(ANCHO_BARRA_CLASE * prob[i]), y + 15),
                      COLORES_VENTANA.get(nombre, (200, 200, 200)), -1)
        if detector.p_frame is not None:
            xf = bx + int(ANCHO_BARRA_CLASE * detector.p_frame[i])
            cv2.line(frame, (xf, y + 1), (xf, y + 17), (255, 255, 255), 2)
        textos.append((bx + ANCHO_BARRA_CLASE + 8, y, f"{prob[i]:.0%}", 14, (235, 235, 235), False))

    # Panel inferior derecho (solo con --ver-vibracion): sacudida de la cámara
    if opciones.ver_vibracion:
        x0, y0 = ancho - 290, alto - 92
        oscurecer(frame, x0, y0, ancho - 10, alto - 8)
        textos.append((x0 + 8, y0 + 4, "Vibración de la cámara", 14, (230, 230, 230), True))
        vibracion = getattr(detector, "vibracion", 0.0)
        bx, bw = x0 + 8, 262
        cv2.rectangle(frame, (bx, y0 + 26), (bx + bw, y0 + 38), (70, 70, 70), -1)
        cv2.rectangle(frame, (bx, y0 + 26), (bx + int(bw * detector.fraccion), y0 + 38),
                      (60, 60, 230) if detector.fraccion >= FRACCION_VIBRACION else (200, 200, 200), -1)
        xu = bx + int(bw * FRACCION_VIBRACION)
        cv2.line(frame, (xu, y0 + 22), (xu, y0 + 42), (255, 255, 255), 1)
        textos.append((x0 + 8, y0 + 42, f"Sacudida fuerte: {detector.fraccion:.0%} de los últimos "
                       f"{VENTANA_VIBRACION_S:.0f} s", 13, BLANCO_TEXTO, False))
        textos.append((x0 + 8, y0 + 60, f"Sacudida mediana {vibracion:.1f} px (umbral {UMBRAL_VIBRACION_PX:.0f})",
                       13, BLANCO_TEXTO, False))
    if en_pausa:
        textos.append((ancho // 2 - 50, alto // 2 - 20, "PAUSA", 36, (255, 255, 255), True))
    return escribir(frame, textos)


# =====================================================================================================
# 5. REPRODUCCIÓN
# =====================================================================================================
es_camara = opciones.video.isdigit()
captura = cv2.VideoCapture(int(opciones.video) if es_camara else opciones.video)
if not captura.isOpened():
    raise SystemExit(f"No se pudo abrir: {opciones.video}")
fps = captura.get(cv2.CAP_PROP_FPS)
fps = fps if 1 < fps < 240 else 30.0
total_frames = int(captura.get(cv2.CAP_PROP_FRAME_COUNT)) if not es_camara else 0
duracion = total_frames / fps if total_frames > 0 else None
ok, frame = captura.read()
if not ok:
    raise SystemExit("El video no tiene frames")
alto_original, ancho_original = frame.shape[:2]
escala = min(ANCHO_VENTANA / ancho_original, ALTO_MAXIMO_VENTANA / alto_original)
tamano_ventana = (int(ancho_original * escala) // 2 * 2, int(alto_original * escala) // 2 * 2)   # (ancho, alto) pares
print(f"{'Cámara' if es_camara else Path(opciones.video).name}: {ancho_original}x{alto_original} a {fps:.1f} fps"
      + (f", {duracion:.1f} s" if duracion else ""), flush=True)

grabador = None
if opciones.guardar:
    Path(opciones.guardar).parent.mkdir(parents=True, exist_ok=True)
    grabador = cv2.VideoWriter(opciones.guardar, cv2.VideoWriter_fourcc(*"mp4v"), fps, tamano_ventana)
NOMBRE_VENTANA = "DisasterAI - tiempo real (q para salir)"
if not opciones.sin_ventana:
    cv2.namedWindow(NOMBRE_VENTANA, cv2.WINDOW_AUTOSIZE)

detector = Detector()
segundos_por_paso = 1 / FPS_MOVIMIENTO
pasos_por_cnn = max(1, int(round(FPS_MOVIMIENTO / FPS_CNN)))   # 10 / 2: la CNN corre uno de cada 5 pasos
numero_frame, numero_paso, siguiente_paso = 0, 0, 0.0
inicio_camara = time.perf_counter()
reloj_inicio, frame_reloj_inicio = time.perf_counter(), 0     # para ir a la velocidad del video
en_pausa, mostrado, leer_frame, terminado = False, None, False, False
ultimo_dibujo = 0.0
visible_al_inicio = None
print("Escenas:", flush=True)

while True:
    if not en_pausa:
        if leer_frame:
            ok, frame = captura.read()
            if not ok:
                terminado = True
                break
        leer_frame = True
        t = (time.perf_counter() - inicio_camara) if es_camara else numero_frame / fps
        if t + 1e-7 >= siguiente_paso:
            detector.paso(frame, t, con_cnn=(numero_paso % pasos_por_cnn == 0))
            numero_paso += 1
            siguiente_paso += segundos_por_paso
            while siguiente_paso <= t:  # (cámara) si llegaron pocos frames, no se acumulan pasos atrasados
                siguiente_paso += segundos_por_paso
        numero_frame += 1
        if opciones.sin_ventana and grabador is None:
            continue
        # Si la computadora va atrasada, se mide igual cada frame (vibración, cortes, CNN) y solo se deja
        # de dibujar ese frame, así el detector ve lo mismo que en analizar_video.py.
        atrasado = (not opciones.sin_ventana and not es_camara and grabador is None and
                    time.perf_counter() > reloj_inicio + (numero_frame - frame_reloj_inicio) / (fps * VELOCIDAD)
                    + 2 / fps)
        if atrasado and time.perf_counter() - ultimo_dibujo < REDIBUJAR_SI_ATRASADO_S:
            continue
        mostrado = dibujar(cv2.resize(frame, tamano_ventana, interpolation=cv2.INTER_AREA), detector, t, duracion, False)
        if grabador is not None:
            grabador.write(mostrado)
    if opciones.sin_ventana:
        continue
    cv2.imshow(NOMBRE_VENTANA, mostrado if not en_pausa
               else dibujar(cv2.resize(frame, tamano_ventana), detector, t, duracion, True))
    ultimo_dibujo = time.perf_counter()

    # Espera lo necesario para ir a la velocidad del video
    if en_pausa or es_camara:
        espera = 0.03
    else:
        espera = reloj_inicio + (numero_frame - frame_reloj_inicio) / (fps * VELOCIDAD) - time.perf_counter()
    tecla = cv2.waitKeyEx(max(1, int(espera * 1000)))

    # Cerrar la ventana con el botón: solo si este sistema reporta la visibilidad (en algunos no la reporta)
    visible = cv2.getWindowProperty(NOMBRE_VENTANA, cv2.WND_PROP_VISIBLE)
    visible_al_inicio = visible if visible_al_inicio is None else visible_al_inicio
    if visible_al_inicio >= 1 and visible < 1:
        break
    if tecla in TECLAS_SALIR:
        break
    if tecla == ord(" "):
        en_pausa = not en_pausa
        reloj_inicio, frame_reloj_inicio = time.perf_counter(), numero_frame
    elif tecla == ord("s"):
        CARPETA_CAPTURAS.mkdir(parents=True, exist_ok=True)
        ruta = CARPETA_CAPTURAS / f"captura_{t:06.1f}s.png"
        cv2.imwrite(str(ruta), mostrado)
        print(f"  captura guardada en {ruta}", flush=True)
    elif (tecla in TECLAS_REGRESAR or tecla in TECLAS_ADELANTAR) and not es_camara:
        salto = SEGUNDOS_SALTO if tecla in TECLAS_ADELANTAR else -SEGUNDOS_SALTO
        destino = max(0, min(total_frames - 1, numero_frame + int(salto * fps)))
        detector.cerrar_escena(t)
        captura.set(cv2.CAP_PROP_POS_FRAMES, destino)
        numero_frame, leer_frame = destino, True
        t = numero_frame / fps
        detector.reiniciar(t)
        siguiente_paso, numero_paso = t, 0
        reloj_inicio, frame_reloj_inicio = time.perf_counter(), numero_frame
        print(f"  (salto a {t:.1f} s)", flush=True)

# =====================================================================================================
# 6. CIERRE
# =====================================================================================================
detector.cerrar_escena(t)
captura.release()
if grabador is not None:
    grabador.release()
    print(f"Video guardado en {opciones.guardar}")
if not opciones.sin_ventana:
    if terminado and mostrado is not None:
        aviso = [(tamano_ventana[0] // 2 - 190, tamano_ventana[1] // 2 - 20,
                  "Fin del video (cualquier tecla para cerrar)", 20, (255, 255, 255), True)]
        cv2.imshow(NOMBRE_VENTANA, escribir(mostrado.copy(), aviso))
        limite = time.perf_counter() + SEGUNDOS_PANTALLA_FINAL
        while time.perf_counter() < limite and cv2.waitKey(100) == -1:
            pass
    cv2.destroyAllWindows()
