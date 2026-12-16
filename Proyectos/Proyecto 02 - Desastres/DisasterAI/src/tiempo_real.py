"""Detección de desastres en tiempo real: reproduce un video y muestra encima lo que detecta la CNN.

Abre una ventana que reproduce el video (o la cámara) a su velocidad normal. Mientras avanza:
  - cada 0.1 s compara colores con el frame anterior para detectar cortes de escena, y mide la vibración
    de la cámara (correlación de fase), igual que src/analizar_video.py;
  - cada 0.5 s clasifica el frame con la CNN (TTA: original, espejo y recorte al centro);
  - la etiqueta grande es el promedio de la escena actual (se reinicia en cada corte), y abajo se ven
    las barras de probabilidad de cada clase;
  - si la cámara tiembla 3 s seguidos dentro de la escena, se marca terremoto.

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

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["earthquake", "flood", "tornado", "wildfire"]
NOMBRES = {"earthquake": "terremoto", "flood": "inundación", "tornado": "tornado", "wildfire": "incendio"}
COLORES = {"terremoto": (60, 60, 230), "inundación": (230, 140, 40), "tornado": (170, 170, 170),
           "tornado/huracán": (170, 170, 170), "incendio": (0, 150, 255), "deslave": (60, 110, 170),
           "sin desastre": (100, 210, 100), "tsunami": (200, 90, 20)}  # BGR
SIN_ACENTO = str.maketrans("áéíóúñÁÉÍÓÚÑ", "aeiounAEIOUN")

modelo_def = ROOT / "models" / "cnn_7clases.keras"
if not modelo_def.exists():
    modelo_def = ROOT / "models" / "cnn_mejorada.keras"

ap = argparse.ArgumentParser(description="Detección de desastres en tiempo real sobre un video o la cámara")
ap.add_argument("video", help="ruta del video, o un número (0, 1...) para usar una cámara")
ap.add_argument("--modelo", default=str(modelo_def))
ap.add_argument("--fps-cnn", type=float, default=2.0, help="veces por segundo que se clasifica un frame")
ap.add_argument("--fps-mov", type=float, default=10.0, help="veces por segundo que se miden cortes y vibración")
ap.add_argument("--umbral-corte", type=float, default=0.5)
ap.add_argument("--umbral-confianza", type=float, default=0.45)
ap.add_argument("--umbral-vibracion", type=float, default=10.0)
ap.add_argument("--min-seg-vibracion", type=float, default=3.0)
ap.add_argument("--ancho", type=int, default=960, help="ancho de la ventana en píxeles")
ap.add_argument("--velocidad", type=float, default=1.0, help="1 = velocidad normal, 2 = el doble")
ap.add_argument("--guardar", default=None, help="guarda lo que se ve en un .mp4")
ap.add_argument("--sin-ventana", action="store_true", help="no abre ventana y procesa lo más rápido posible")
ap.add_argument("--con-deslave", action="store_true",
                help="muestra también la clase deslave (por defecto se oculta y nunca se elige)")
args = ap.parse_args()


# ---------- Mismo preprocesamiento que analizar_video.py ----------
def quitar_bordes(img: np.ndarray, umbral: int = 25) -> np.ndarray:
    """Recorta barras negras (videos verticales o con bordes) antes de clasificar."""
    g = cv2.resize(img, (img.shape[1] // 4, img.shape[0] // 4), interpolation=cv2.INTER_AREA).max(axis=2)
    escala_f, escala_c = img.shape[0] / g.shape[0], img.shape[1] / g.shape[1]
    filas = (np.where(np.percentile(g, 95, axis=1) > umbral)[0] * escala_f).astype(int)
    cols = (np.where(np.percentile(g, 95, axis=0) > umbral)[0] * escala_c).astype(int)
    if len(filas) == 0 or len(cols) == 0:
        return img
    filas = np.array([filas[0], min(filas[-1] + int(escala_f), img.shape[0] - 1)])
    cols = np.array([cols[0], min(cols[-1] + int(escala_c), img.shape[1] - 1)])
    if filas[1] - filas[0] < img.shape[0] * 0.3 or cols[1] - cols[0] < img.shape[1] * 0.3:
        return img
    return img[filas[0]:filas[1] + 1, cols[0]:cols[1] + 1]


def a_entrada(img: np.ndarray) -> np.ndarray:
    """Recorta al centro a 16:9 y reduce a 144x256, como en el entrenamiento."""
    h, w = img.shape[:2]
    if w / h > 16 / 9:
        nw = int(h * 16 / 9); x0 = (w - nw) // 2; img = img[:, x0:x0 + nw]
    elif w / h < 16 / 9:
        nh = int(w * 9 / 16); y0 = (h - nh) // 2; img = img[y0:y0 + nh]
    return cv2.resize(img, (256, 144), interpolation=cv2.INTER_AREA)


def histograma(img_bgr):
    hsv = cv2.cvtColor(cv2.resize(img_bgr, (160, 90)), cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [32, 16], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


# ---------- Modelo ----------
modelo = tf.keras.models.load_model(args.modelo)
H, W = modelo.input_shape[1:3]
info = Path(args.modelo).with_suffix(".json")
if info.exists():
    meta = json.loads(info.read_text())
    CLASSES = meta["classes"]; NOMBRES = dict(zip(meta["classes"], meta["nombres"]))
assert modelo.output_shape[-1] == len(CLASSES), "el número de clases del modelo no coincide"
# Deslave no se muestra en la interfaz: se quita su probabilidad y se reparte entre las demás clases
# (el orden entre las otras no cambia). Con --con-deslave se vuelve a mostrar.
VISIBLES = [k for k, c in enumerate(CLASSES) if args.con_deslave or NOMBRES[c] != "deslave"]
ETIQUETAS = [NOMBRES[CLASSES[k]] for k in VISIBLES]
print(f"Modelo {Path(args.modelo).name}: {', '.join(ETIQUETAS)}", flush=True)


def predecir(frame_bgr: np.ndarray) -> np.ndarray:
    x = a_entrada(quitar_bordes(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))).astype(np.float32)
    vistas = [x, x[:, ::-1], x[11:133, 19:237]]  # TTA, igual que evaluar.py y analizar_video.py
    lote = tf.stack([tf.image.resize(v, (H, W)) for v in vistas])
    p = modelo(lote, training=False).numpy().mean(axis=0)[VISIBLES]
    return p / p.sum()


predecir(np.zeros((360, 640, 3), np.uint8))  # la primera llamada es lenta; se hace antes de reproducir


# ---------- Estado de la detección (solo con lo que ya pasó) ----------
class Detector:
    def __init__(self):
        self.ventana = cv2.createHanningWindow((320, 180), cv2.CV_32F)
        self.escenas = []
        self.p_frame = None
        self.ult_cnn = None       # (t, probabilidades) de la última vez que se usó la CNN
        self.reiniciar(0.0)

    def reiniciar(self, t: float, escena_nueva: bool = True):
        """Olvida el frame anterior (tras un salto o al empezar) y abre una escena nueva en t."""
        self.prev = None          # (gris, histograma, desplazamiento) del último paso
        self.pendiente = None     # corte candidato que se confirma en el paso siguiente
        self.dif_ant = 0.0
        self.sacudidas = deque([0.0] * int(args.fps_mov), maxlen=int(args.fps_mov))
        self.silencio_hasta = t + 0.35
        if escena_nueva:
            self.abrir_escena(t)

    def abrir_escena(self, t: float):
        self.ini = t
        self.suma = np.zeros(len(ETIQUETAS))
        self.n = 0
        self.racha = self.mejor_racha = 0.0
        self.ultimo_corte = t

    def decision(self):
        """Etiqueta de la escena actual, con la misma regla que analizar_video.py."""
        if self.mejor_racha >= args.min_seg_vibracion:
            return "terremoto", True, f"vibración de cámara sostenida {self.mejor_racha:.1f} s"
        if self.n == 0:
            return None, False, "analizando…"
        prob = self.suma / self.n
        conf = float(prob.max())
        seguro = conf >= args.umbral_confianza
        motivo = f"CNN, promedio de {self.n} frames" + ("" if seguro else f"; poco seguro ({conf:.2f})")
        return ETIQUETAS[int(prob.argmax())], seguro, motivo

    def cerrar_escena(self, fin: float):
        etiqueta, seguro, motivo = self.decision()
        if fin - self.ini > 0.05:
            fila = (self.ini, fin, etiqueta or "?", motivo)
            self.escenas.append(fila)
            print(f"  {fila[0]:6.1f}–{fila[1]:6.1f} s  {fila[2]:15s} ({fila[3]})", flush=True)

    def paso(self, frame_bgr: np.ndarray, t: float, con_cnn: bool):
        """Un paso de 0.1 s: cortes de escena, vibración y (cada 0.5 s) la CNN."""
        g = cv2.cvtColor(cv2.resize(frame_bgr, (320, 180), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY).astype(np.float32)
        h = histograma(frame_bgr)
        sac, desp = 0.0, (0.0, 0.0)
        if self.prev is not None:
            g0, h0, d0 = self.prev
            corr = cv2.compareHist(h0, h, cv2.HISTCMP_CORREL)
            dif = float(np.abs(g - g0).mean())
            # Un corte "de pico" se confirma un paso después: la diferencia debe ser el doble que la de
            # antes y la de después (si sigue alta es movimiento rápido, no un corte).
            if self.pendiente is not None:
                t_c, dif_c, dif_antes = self.pendiente
                if dif_c > 40 and dif_c > 2.0 * max(dif_antes, dif):
                    self.cortar(t_c)
                self.pendiente = None
            if corr < args.umbral_corte:
                self.cortar(t)
            else:
                self.pendiente = (t, dif, self.dif_ant)
            self.dif_ant = dif
            (dx, dy), _ = cv2.phaseCorrelate(g0, g, self.ventana)
            desp = (dx, dy)
            sac = float(np.hypot(dx - d0[0], dy - d0[1]))
        self.prev = (g, h, desp)
        if t < self.silencio_hasta:
            sac = 0.0
        self.sacudidas.append(sac)
        self.vib = float(np.median(self.sacudidas))
        self.racha = self.racha + 1 / args.fps_mov if self.vib >= args.umbral_vibracion else 0.0
        self.mejor_racha = max(self.mejor_racha, self.racha)
        if con_cnn:
            self.p_frame = predecir(frame_bgr)
            self.suma += self.p_frame
            self.n += 1
            self.ult_cnn = (t, self.p_frame)

    def cortar(self, t: float):
        if t - self.ultimo_corte < 1.0:  # se juntan cortes muy cercanos (flashes, transiciones)
            return
        # un corte "de pico" se confirma 0.1 s tarde: si la CNN ya clasificó ese frame, pasa a la escena nueva
        mover = self.ult_cnn is not None and self.ult_cnn[0] >= t and self.n > 0
        if mover:
            self.suma -= self.ult_cnn[1]; self.n -= 1
        self.cerrar_escena(t)
        self.abrir_escena(t)
        if mover:
            self.suma += self.ult_cnn[1]; self.n += 1
        self.silencio_hasta = t + 0.35
        self.sacudidas.extend([0.0] * self.sacudidas.maxlen)


# ---------- Dibujo ----------
def cargar_fuente(tam: int, negrita: bool = False):
    nombres = (["Arial Bold.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf"] if negrita else []) + \
              ["Arial.ttf", "DejaVuSans.ttf", "arial.ttf", "Helvetica.ttc"]
    carpetas = ["/System/Library/Fonts/Supplemental", "/System/Library/Fonts", "/Library/Fonts",
                "/usr/share/fonts/truetype/dejavu", "C:/Windows/Fonts"]
    for n in nombres:
        for c in carpetas:
            if Path(c, n).exists():
                return ImageFont.truetype(str(Path(c, n)), tam)
    return None


FUENTES = {}


def fuente(tam, negrita=False):
    if (tam, negrita) not in FUENTES:
        FUENTES[(tam, negrita)] = cargar_fuente(tam, negrita)
    return FUENTES[(tam, negrita)]


def escribir(img, textos):
    """Dibuja todos los textos de una vez. Con PIL si hay fuente (con acentos), si no con OpenCV."""
    if fuente(16) is None:
        for x, y, txt, tam, color, negrita in textos:
            cv2.putText(img, txt.translate(SIN_ACENTO), (x, y + tam), cv2.FONT_HERSHEY_SIMPLEX, tam / 30,
                        color, 2 if negrita else 1, cv2.LINE_AA)
        return img
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for x, y, txt, tam, color, negrita in textos:
        d.text((x, y), txt, font=fuente(tam, negrita), fill=color[::-1])
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def oscurecer(img, x0, y0, x1, y1, a=0.55):
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * (1 - a)).astype(np.uint8)


def dibujar(frame, det: Detector, t: float, duracion: float | None, pausa: bool):
    alto, ancho = frame.shape[:2]
    textos = []
    etiqueta, seguro, motivo = det.decision()
    color = COLORES.get(etiqueta, (230, 230, 230))
    # Barra superior: decisión de la escena
    oscurecer(frame, 0, 0, ancho, 74)
    titulo = (etiqueta or "analizando…").upper() + ("" if seguro or etiqueta is None else "  (poco seguro)")
    textos.append((14, 6, titulo, 32, color, True))
    linea2 = f"Escena desde {det.ini:.1f} s · {motivo}"
    if det.p_frame is not None:
        k = int(det.p_frame.argmax())
        linea2 = f"Frame actual: {ETIQUETAS[k]} {det.p_frame[k]:.0%}   ·   " + linea2
    textos.append((14, 46, linea2, 15, (225, 225, 225), False))
    reloj = f"{t:5.1f} s" + (f" / {duracion:.1f} s" if duracion else "")
    textos.append((ancho - 150, 10, reloj, 16, (225, 225, 225), False))
    # Panel inferior izquierdo: probabilidad promedio de la escena (barra) y del frame actual (raya blanca)
    fila = 21
    x0, y0 = 10, alto - 12 - fila * len(ETIQUETAS) - 24
    oscurecer(frame, x0, y0, x0 + 340, alto - 8)
    textos.append((x0 + 8, y0 + 4, "Probabilidad en la escena", 14, (230, 230, 230), True))
    prob = det.suma / det.n if det.n else np.zeros(len(ETIQUETAS))
    for i, nom in enumerate(ETIQUETAS):
        y = y0 + 26 + i * fila
        textos.append((x0 + 8, y, nom, 14, (235, 235, 235), False))
        bx, bw = x0 + 145, 140
        cv2.rectangle(frame, (bx, y + 3), (bx + bw, y + 15), (70, 70, 70), -1)
        cv2.rectangle(frame, (bx, y + 3), (bx + int(bw * prob[i]), y + 15), COLORES.get(nom, (200, 200, 200)), -1)
        if det.p_frame is not None:
            xf = bx + int(bw * det.p_frame[i])
            cv2.line(frame, (xf, y + 1), (xf, y + 17), (255, 255, 255), 2)
        textos.append((bx + bw + 8, y, f"{prob[i]:.0%}", 14, (235, 235, 235), False))
    # Panel inferior derecho: vibración de la cámara
    x0, y0 = ancho - 290, alto - 92
    oscurecer(frame, x0, y0, ancho - 10, alto - 8)
    textos.append((x0 + 8, y0 + 4, "Vibración de la cámara", 14, (230, 230, 230), True))
    vib = getattr(det, "vib", 0.0)
    bx, bw = x0 + 8, 262
    cv2.rectangle(frame, (bx, y0 + 26), (bx + bw, y0 + 38), (70, 70, 70), -1)
    cv2.rectangle(frame, (bx, y0 + 26), (bx + int(bw * min(vib / (2 * args.umbral_vibracion), 1)), y0 + 38),
                  (60, 60, 230) if vib >= args.umbral_vibracion else (200, 200, 200), -1)
    cv2.line(frame, (bx + bw // 2, y0 + 22), (bx + bw // 2, y0 + 42), (255, 255, 255), 1)
    textos.append((x0 + 8, y0 + 42, f"{vib:.1f} px (umbral {args.umbral_vibracion:.0f})", 13, (225, 225, 225), False))
    textos.append((x0 + 8, y0 + 60, f"Temblor: {det.racha:.1f} s  ·  máximo {det.mejor_racha:.1f} de {args.min_seg_vibracion:.0f} s",
                   13, (60, 60, 230) if det.mejor_racha >= args.min_seg_vibracion else (225, 225, 225), False))
    if pausa:
        textos.append((ancho // 2 - 50, alto // 2 - 20, "PAUSA", 36, (255, 255, 255), True))
    return escribir(frame, textos)


# ---------- Reproducción ----------
es_camara = args.video.isdigit()
cap = cv2.VideoCapture(int(args.video) if es_camara else args.video)
if not cap.isOpened():
    raise SystemExit(f"No se pudo abrir: {args.video}")
fps = cap.get(cv2.CAP_PROP_FPS)
fps = fps if 1 < fps < 240 else 30.0
n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not es_camara else 0
duracion = n_frames / fps if n_frames > 0 else None
ok, frame = cap.read()
if not ok:
    raise SystemExit("El video no tiene frames")
alto0, ancho0 = frame.shape[:2]
escala = min(args.ancho / ancho0, 720 / alto0)
tam = (int(ancho0 * escala) // 2 * 2, int(alto0 * escala) // 2 * 2)
print(f"{'Cámara' if es_camara else Path(args.video).name}: {ancho0}x{alto0} a {fps:.1f} fps"
      + (f", {duracion:.1f} s" if duracion else ""), flush=True)

escritor = None
if args.guardar:
    Path(args.guardar).parent.mkdir(parents=True, exist_ok=True)
    escritor = cv2.VideoWriter(args.guardar, cv2.VideoWriter_fourcc(*"mp4v"), fps, tam)
VENTANA = "DisasterAI - tiempo real (q para salir)"
if not args.sin_ventana:
    cv2.namedWindow(VENTANA, cv2.WINDOW_AUTOSIZE)

det = Detector()
paso_mov, cada_cnn = 1 / args.fps_mov, max(1, int(round(args.fps_mov / args.fps_cnn)))
i, n_paso, siguiente = 0, 0, 0.0
t_cam0 = time.perf_counter()
reloj0, i_reloj0 = time.perf_counter(), 0
pausa, mostrado, leer, terminado = False, None, False, False
visible0 = None
IZQ, DER = {ord("a"), 2424832, 65361, 63234}, {ord("d"), 2555904, 65363, 63235}
print("Escenas:", flush=True)

while True:
    if not pausa:
        if leer:
            ok, frame = cap.read()
            if not ok:
                terminado = True
                break
        leer = True
        t = (time.perf_counter() - t_cam0) if es_camara else i / fps
        if t + 1e-7 >= siguiente:
            det.paso(frame, t, con_cnn=(n_paso % cada_cnn == 0))
            n_paso += 1
            siguiente += paso_mov
            while siguiente <= t:  # si se saltaron frames, no se acumulan pasos atrasados
                siguiente += paso_mov
        mostrado = dibujar(cv2.resize(frame, tam, interpolation=cv2.INTER_AREA), det, t, duracion, False)
        if escritor is not None:
            escritor.write(mostrado)
        i += 1
    if args.sin_ventana:
        continue
    cv2.imshow(VENTANA, mostrado if not pausa else dibujar(cv2.resize(frame, tam), det, t, duracion, True))
    # Espera lo necesario para ir a la velocidad del video
    espera = 0.03 if pausa or es_camara else reloj0 + (i - i_reloj0) / (fps * args.velocidad) - time.perf_counter()
    tecla = cv2.waitKeyEx(max(1, int(espera * 1000)))
    if not pausa and not es_camara and espera < -2 / fps:  # vamos atrasados: se saltan frames sin dibujarlos
        for _ in range(min(int(-espera * fps * args.velocidad), 5)):
            if not cap.grab():
                break
            i += 1
    # Cerrar la ventana con el botón: solo si este sistema reporta la visibilidad (en algunos no la reporta)
    visible = cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE)
    visible0 = visible if visible0 is None else visible0
    if visible0 >= 1 and visible < 1:
        break
    if tecla in (ord("q"), 27):
        break
    if tecla == ord(" "):
        pausa = not pausa
        reloj0, i_reloj0 = time.perf_counter(), i
    elif tecla == ord("s"):
        carpeta = ROOT / "reports" / "capturas"; carpeta.mkdir(parents=True, exist_ok=True)
        ruta = carpeta / f"captura_{t:06.1f}s.png"
        cv2.imwrite(str(ruta), mostrado); print(f"  captura guardada en {ruta}", flush=True)
    elif (tecla in IZQ or tecla in DER) and not es_camara:
        nuevo = max(0, min(n_frames - 1, i + int((5 if tecla in DER else -5) * fps)))
        det.cerrar_escena(t)
        cap.set(cv2.CAP_PROP_POS_FRAMES, nuevo)
        i, leer = nuevo, True
        t = i / fps
        det.reiniciar(t)
        siguiente, n_paso = t, 0
        reloj0, i_reloj0 = time.perf_counter(), i
        print(f"  (salto a {t:.1f} s)", flush=True)

det.cerrar_escena(t)
cap.release()
if escritor is not None:
    escritor.release()
    print(f"Video guardado en {args.guardar}")
if not args.sin_ventana:
    if terminado and mostrado is not None:
        fin = escribir(mostrado.copy(), [(tam[0] // 2 - 190, tam[1] // 2 - 20,
                                         "Fin del video (cualquier tecla para cerrar)", 20, (255, 255, 255), True)])
        cv2.imshow(VENTANA, fin)
        limite = time.perf_counter() + 15
        while time.perf_counter() < limite and cv2.waitKey(100) == -1:
            pass
    cv2.destroyAllWindows()
