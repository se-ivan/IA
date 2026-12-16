"""Analiza un video y detecta qué desastre aparece en cada tramo.

Pasos:
  1. Lee el video con OpenCV: frames a 10 fps (para movimiento y cortes) y a 2 fps (para la CNN).
  2. Detecta cortes de escena comparando histogramas de color entre frames seguidos.
  3. Recorta las barras negras (videos verticales o con bordes) antes de clasificar.
  4. Clasifica cada frame con la CNN (models/cnn_7clases.keras por defecto; otra con --modelo) usando TTA.
  5. Promedia las probabilidades de cada escena (un frame suelto se equivoca más que la escena entera).
  6. Mide la vibración de la cámara con correlación de fase. Un temblor sacude la imagen entera
     muy rápido; si eso se sostiene varios segundos, la escena se marca como terremoto.
     La CNN no puede ver un sismo en una ciudad que todavía no se ha dañado: solo el movimiento lo delata.
  7. Si la confianza de la escena es baja, se marca como "poco seguro" (columna seguro = no).

Salidas (en la carpeta --salida):
  frames.csv            probabilidades por frame (2 fps) y vibración
  escenas.csv           una fila por escena: inicio, fin, etiqueta, confianza, motivo
  linea_tiempo.png      gráfica de probabilidades y vibración en el tiempo
  video_anotado.mp4     el video con la etiqueta encima (si no se usa --sin-video)

Uso:
  .venv311/bin/python src/analizar_video.py "ruta/al/video.mp4"
  .venv311/bin/python src/analizar_video.py video.mp4 --salida reports/video_demo --umbral-confianza 0.45
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import cv2
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["earthquake", "flood", "tornado", "wildfire"]
NOMBRES = {"earthquake": "terremoto", "flood": "inundación", "tornado": "tornado", "wildfire": "incendio"}
SIN_ACENTO = str.maketrans("áéíóúñÁÉÍÓÚÑ", "aeiounAEIOUN")  # OpenCV no dibuja acentos
COLORES = {"terremoto": (40, 40, 220), "inundación": (220, 120, 30), "tornado": (120, 120, 120),
           "tornado/huracán": (120, 120, 120), "incendio": (0, 140, 255), "deslave": (40, 90, 140),
           "sin desastre": (90, 200, 90), "tsunami": (160, 60, 0)}

ap = argparse.ArgumentParser()
ap.add_argument("video")
# Por defecto el modelo de 7 clases (con tsunami), que fue el que más acertó en el video de prueba.
# Si no existe, el de 4 clases. Otros: --modelo models/cnn_6clases.keras o models/cnn_mejorada.keras
_por_defecto = ROOT / "models" / "cnn_7clases.keras"
if not _por_defecto.exists():
    _por_defecto = ROOT / "models" / "cnn_mejorada.keras"
ap.add_argument("--modelo", default=str(_por_defecto))
ap.add_argument("--salida", default=None, help="carpeta de resultados (por defecto reports/video_<nombre>)")
ap.add_argument("--fps-cnn", type=float, default=2.0)
ap.add_argument("--fps-mov", type=float, default=10.0)
ap.add_argument("--umbral-corte", type=float, default=0.5, help="correlación de histogramas bajo la cual hay corte")
ap.add_argument("--umbral-confianza", type=float, default=0.45)
ap.add_argument("--umbral-vibracion", type=float, default=10.0,
                help="sacudida mediana (px a 320 de ancho, en 0.1 s) para considerar temblor")
ap.add_argument("--min-seg-vibracion", type=float, default=3.0, help="segundos seguidos de vibración para marcar terremoto")
ap.add_argument("--sin-video", action="store_true", help="no generar video anotado")
args = ap.parse_args()

video = Path(args.video)
OUT = Path(args.salida) if args.salida else ROOT / "reports" / f"video_{video.stem.replace(' ', '_')}"
OUT.mkdir(parents=True, exist_ok=True)


# ---------- 1. Lectura de frames ----------
def quitar_bordes(img: np.ndarray, umbral: int = 25) -> np.ndarray:
    """Recorta barras negras (pillarbox/letterbox) para no confundir a la CNN."""
    # Una fila/columna es borde solo si casi todos sus píxeles son negros (percentil 95 bajo);
    # así no se recortan escenas oscuras de noche, solo las barras de verdad.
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
    """Igual que en entrenamiento: 144x256 (16:9). Si el recorte no es 16:9, se recorta al centro."""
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


def leer_frames(ruta: Path, fps_mov: float, fps_cnn: float):
    """Lee el video una vez. A fps_mov guarda gris 320x180 e histograma; a fps_cnn guarda la imagen para la CNN."""
    cap = cv2.VideoCapture(str(ruta))
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir el video: {ruta}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cada = max(1, int(round(fps_mov / fps_cnn)))
    tiempos, gris, hist, cnn, idx_cnn = [], [], [], [], []
    i, n, siguiente = 0, 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i + 1e-6 >= siguiente:
            tiempos.append(i / fps)
            gris.append(cv2.cvtColor(cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
            hist.append(histograma(frame))
            if n % cada == 0:
                idx_cnn.append(n)
                cnn.append(a_entrada(quitar_bordes(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))))
            n += 1
            siguiente += fps / fps_mov
        i += 1
    cap.release()
    return (np.array(tiempos), np.stack(gris).astype(np.float32), hist,
            np.stack(cnn).astype(np.float32), np.array(idx_cnn), fps)


print("Leyendo video…", flush=True)
t_mov, gris, hist, X, idx_cnn, fps_video = leer_frames(video, args.fps_mov, args.fps_cnn)
duracion = t_mov[-1] if len(t_mov) else 0
print(f"  {len(t_mov)} frames a {args.fps_mov} fps, {duracion:.1f} s", flush=True)

# ---------- 2. Cortes de escena ----------
# Dos señales: (a) cambia mucho la distribución de colores, o (b) hay un "pico" de diferencia
# entre dos frames seguidos que no se sostiene (un corte), a diferencia de un movimiento rápido continuo.
corr = np.array([1.0] + [cv2.compareHist(hist[i - 1], hist[i], cv2.HISTCMP_CORREL) for i in range(1, len(hist))])
dif = np.r_[0.0, np.abs(np.diff(gris, axis=0)).mean(axis=(1, 2))]
vecinos = np.maximum(np.r_[0.0, dif[:-1]], np.r_[dif[1:], 0.0])
pico = (dif > 40) & (dif > 2.0 * vecinos)
cortes = [0.0] + [t_mov[i] for i in range(1, len(corr)) if corr[i] < args.umbral_corte or pico[i]]
# junta cortes muy cercanos (flashes, transiciones)
limpios = [cortes[0]]
for c in cortes[1:]:
    if c - limpios[-1] >= 1.0:
        limpios.append(c)
escenas = list(zip(limpios, limpios[1:] + [duracion + 1 / args.fps_mov]))
print(f"  {len(escenas)} escenas", flush=True)

# ---------- 3-4. CNN por frame ----------
modelo = tf.keras.models.load_model(args.modelo)
H, W = modelo.input_shape[1:3]
# Si el modelo trae un .json con sus clases (p. ej. cnn_6clases.json), se usan esas.
info = Path(args.modelo).with_suffix(".json")
if info.exists():
    meta = json.loads(info.read_text())
    CLASSES = meta["classes"]; NOMBRES = dict(zip(meta["classes"], meta["nombres"]))
assert modelo.output_shape[-1] == len(CLASSES), "el número de clases del modelo no coincide"
print(f"  modelo {Path(args.modelo).name}: {', '.join(NOMBRES[c] for c in CLASSES)}", flush=True)

def predecir(b):
    vistas = [b, b[:, :, ::-1], b[:, 11:133, 19:237]]  # TTA, igual que evaluar.py
    return np.mean([modelo(tf.image.resize(v, (H, W)), training=False).numpy() for v in vistas], axis=0)

P = np.concatenate([predecir(X[i:i + 64]) for i in range(0, len(X), 64)])
t_cnn = t_mov[idx_cnn]

# ---------- 6. Vibración de cámara ----------
ventana = cv2.createHanningWindow((320, 180), cv2.CV_32F)
desp = np.zeros((len(gris), 2), np.float32)
for i in range(1, len(gris)):
    (dx, dy), _ = cv2.phaseCorrelate(gris[i - 1], gris[i], ventana)
    desp[i] = (dx, dy)
# "sacudida": cuánto cambia el desplazamiento de un frame al siguiente (aceleración aparente).
# Un paneo suave o un auto avanzando cambian poco; un sismo cambia de dirección muy rápido.
sacudida = np.r_[0, 0, np.sqrt((np.diff(desp[1:], axis=0) ** 2).sum(1))]
cerca_corte = np.zeros(len(t_mov), bool)
for c in limpios[1:]:
    cerca_corte |= np.abs(t_mov - c) < 0.35
sacudida[cerca_corte] = 0
k = int(args.fps_mov)  # mediana móvil de 1 s
vib = np.array([np.median(sacudida[max(0, i - k // 2): i + k // 2 + 1]) for i in range(len(sacudida))])
tiembla = vib >= args.umbral_vibracion

# ---------- 5-7. Decisión por escena ----------
filas_escena = []
for ini, fin in escenas:
    m_cnn = (t_cnn >= ini) & (t_cnn < fin)
    m_mov = (t_mov >= ini) & (t_mov < fin)
    prob = P[m_cnn].mean(0) if m_cnn.any() else np.full(4, 0.25)
    # tramo más largo con vibración sostenida
    racha = mejor = 0
    for v in tiembla[m_mov]:
        racha = racha + 1 if v else 0
        mejor = max(mejor, racha)
    seg_vib = mejor / args.fps_mov
    clase = CLASSES[int(prob.argmax())]
    conf = float(prob.max())
    if seg_vib >= args.min_seg_vibracion:
        etiqueta, seguro, motivo = "terremoto", True, f"vibración de cámara sostenida {seg_vib:.1f} s"
    else:
        etiqueta, seguro = NOMBRES[clase], conf >= args.umbral_confianza
        motivo = f"CNN, promedio de {int(m_cnn.sum())} frames" + ("" if seguro else f"; poco seguro ({conf:.2f})")
    filas_escena.append({"inicio_s": round(ini, 2), "fin_s": round(min(fin, duracion), 2), "etiqueta": etiqueta,
                         "seguro": "sí" if seguro else "no", "confianza_cnn": round(conf, 3), "segundos_vibracion": round(seg_vib, 1), "motivo": motivo,
                         **{f"p_{NOMBRES[c]}": round(float(p), 3) for c, p in zip(CLASSES, prob)}})

with (OUT / "escenas.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(filas_escena[0])); w.writeheader(); w.writerows(filas_escena)
with (OUT / "frames.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["tiempo_s"] + [f"p_{NOMBRES[c]}" for c in CLASSES] + ["prediccion_frame", "vibracion"])
    for t, p, i in zip(t_cnn, P, idx_cnn):
        w.writerow([round(t, 2)] + [round(float(x), 4) for x in p] + [NOMBRES[CLASSES[int(p.argmax())]], round(float(vib[i]), 2)])

print("\nEscenas detectadas:")
for e in filas_escena:
    print(f"  {e['inicio_s']:6.1f}–{e['fin_s']:6.1f} s  {e['etiqueta']:11s} ({e['motivo']})")

# ---------- Línea de tiempo ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(12, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.6, 0.8]})
colores_mpl = {"terremoto": "#c0392b", "inundación": "#2471a3", "tornado": "#7f8c8d", "tornado/huracán": "#7f8c8d",
               "incendio": "#e67e22", "deslave": "#8c5a2b", "sin desastre": "#58b05c",
               "tsunami": "#0b3d6b"}
for c, p in zip(CLASSES, P.T):
    a1.plot(t_cnn, p, label=NOMBRES[c], color=colores_mpl[NOMBRES[c]], lw=1.4)
a1.set_ylabel("probabilidad CNN"); a1.set_ylim(0, 1); a1.legend(loc="upper right", ncol=len(CLASSES), fontsize=8, frameon=False)
a2.plot(t_mov, vib, color="#444", lw=1); a2.axhline(args.umbral_vibracion, color="#c0392b", ls="--", lw=1)
a2.set_ylabel("vibración (px)")
for e in filas_escena:
    seguro = e["seguro"] == "sí"
    a3.axvspan(e["inicio_s"], e["fin_s"], color=colores_mpl[e["etiqueta"]], alpha=1.0 if seguro else 0.35,
               hatch=None if seguro else "//")
    a3.text((e["inicio_s"] + e["fin_s"]) / 2, 0.5, e["etiqueta"] + ("" if seguro else "?"), ha="center", va="center", fontsize=8)
for ax in (a1, a2):
    for ini, _ in escenas[1:]:
        ax.axvline(ini, color="#bbb", lw=0.6)
a3.set_yticks([]); a3.set_xlabel("tiempo (s)"); a3.set_ylabel("decisión", rotation=0, ha="right", va="center")
fig.suptitle(f"Análisis de {video.name}")
fig.tight_layout(); fig.savefig(OUT / "linea_tiempo.png", dpi=130); plt.close(fig)

# ---------- Video anotado ----------
if not args.sin_video:
    print("Escribiendo video anotado…", flush=True)
    cap = cv2.VideoCapture(str(video))
    ancho, alto = 960, 540
    out = cv2.VideoWriter(str(OUT / "video_anotado_tmp.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps_video, (ancho, alto))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps_video
        e = next((x for x in filas_escena if x["inicio_s"] <= t < x["fin_s"] + 1e-3), filas_escena[-1])
        j = min(int(np.searchsorted(t_cnn, t, side="right")) - 1, len(P) - 1)
        frame = cv2.resize(frame, (ancho, alto))
        color = COLORES[e["etiqueta"]]
        cv2.rectangle(frame, (0, 0), (ancho, 62), (0, 0, 0), -1)
        cv2.putText(frame, (f"Escena: {e['etiqueta'].upper()}" + ("" if e["seguro"] == "sí" else " (poco seguro)")).translate(SIN_ACENTO), (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
        detalle = (f"frame: {NOMBRES[CLASSES[int(P[max(j, 0)].argmax())]]} {P[max(j, 0)].max():.2f} | vibracion {vib[min(int(t * args.fps_mov), len(vib) - 1)]:.1f}").translate(SIN_ACENTO)
        cv2.putText(frame, detalle, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        out.write(frame)
        i += 1
    cap.release(); out.release()
    # cv2 escribe caracteres sin acentos; se recodifica a H.264 si hay ffmpeg (archivo más chico y compatible)
    tmp, final = OUT / "video_anotado_tmp.mp4", OUT / "video_anotado.mp4"
    if shutil.which("ffmpeg") and os.system(f'ffmpeg -v error -y -i "{tmp}" -c:v libx264 -crf 26 -pix_fmt yuv420p "{final}"') == 0:
        tmp.unlink()
    else:
        tmp.replace(final)  # sin ffmpeg se queda el mp4 de OpenCV (se ve bien, solo pesa más)

print(f"\nResultados en {OUT}")
