"""Analiza un video completo y detecta qué desastre aparece en cada tramo.

Pasos:
  1. Lee el video con OpenCV: frames a 10 fps (para movimiento y cortes) y a 2 fps (para la CNN).
  2. Detecta cortes de escena comparando histogramas de color entre frames seguidos.
  3. Recorta las barras negras (videos verticales o con bordes) antes de clasificar.
  4. Clasifica cada frame con la CNN (models/cnn_7clases.keras por defecto; otra con --modelo) usando TTA.
  5. Mide la vibración de la cámara con correlación de fase. Un temblor sacude la imagen entera
     muy rápido; si en 2 s seguidos la mayoría (60%) de las mediciones pasan de 10 px, es terremoto.
     La CNN no puede ver un sismo en una ciudad que todavía no se ha dañado: solo el movimiento lo delata.
  6. Promedia las probabilidades de cada escena (un frame suelto se equivoca más que la escena entera).
     Si la confianza de la escena es baja, se marca como "poco seguro" (columna seguro = no).

Salidas (en la carpeta --salida):
  frames.csv            probabilidades por frame (2 fps) y vibración
  escenas.csv           una fila por escena: inicio, fin, etiqueta, confianza, motivo
  linea_tiempo.png      gráfica de probabilidades y temblor en el tiempo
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

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # menos mensajes de TensorFlow en la terminal
import cv2
import numpy as np
import tensorflow as tf

import comun
from comun import (CARPETA_MODELOS, CARPETA_REPORTES, CLASES_4, COLORES_BGR, NOMBRES_4, SIN_ACENTO, a_gris,
                   frame_a_entrada, histograma_color, quitar_bordes, vistas_tta)

# =====================================================================================================
# 1. CONFIGURACIÓN
# =====================================================================================================
# Modelo por defecto: el de 7 clases (con tsunami), que fue el que más acertó en el video de prueba.
# Si no existe, el de 4 clases. Otros: --modelo models/cnn_6clases.keras o models/cnn_mejorada.keras
MODELO_POR_DEFECTO = CARPETA_MODELOS / "cnn_7clases.keras"
if not MODELO_POR_DEFECTO.exists():
    MODELO_POR_DEFECTO = CARPETA_MODELOS / "cnn_mejorada.keras"

# Clases si el modelo no trae su .json (el de 4 clases)
CLASES = CLASES_4
NOMBRES = dict(zip(CLASES_4, NOMBRES_4))

TAMANO_LOTE_CNN = 64                  # frames que se clasifican a la vez
TAMANO_VIDEO_ANOTADO = (960, 540)     # (ancho, alto) del video de salida
ALTO_BARRA_TEXTO = 62                 # franja negra de arriba donde va la etiqueta
MEDIANA_VIBRACION_S = 1.0             # la vibración que se muestra es la mediana de 1 s (solo informativa)
# Los umbrales de cortes, vibración y confianza están en src/comun.py (sección 5) para que analizar_video.py
# y tiempo_real.py den exactamente lo mismo. Se pueden cambiar aquí desde la terminal (ver --help).


def leer_opciones():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--modelo", default=str(MODELO_POR_DEFECTO))
    ap.add_argument("--salida", default=None, help="carpeta de resultados (por defecto reports/video_<nombre>)")
    ap.add_argument("--fps-cnn", type=float, default=comun.FPS_CNN)
    ap.add_argument("--fps-mov", type=float, default=comun.FPS_MOVIMIENTO)
    ap.add_argument("--umbral-corte", type=float, default=comun.UMBRAL_CORTE,
                    help="correlación de histogramas bajo la cual hay corte")
    ap.add_argument("--umbral-confianza", type=float, default=comun.UMBRAL_CONFIANZA)
    ap.add_argument("--umbral-vibracion", type=float, default=comun.UMBRAL_VIBRACION_PX,
                    help="sacudida (px a 320 de ancho, en 0.1 s) que cuenta como fuerte")
    ap.add_argument("--ventana-vibracion", type=float, default=comun.VENTANA_VIBRACION_S,
                    help="segundos de la ventana para medir el temblor")
    ap.add_argument("--fraccion-vibracion", type=float, default=comun.FRACCION_VIBRACION,
                    help="fracción de la ventana con sacudida >= umbral para marcar terremoto")
    ap.add_argument("--sin-video", action="store_true", help="no generar video anotado")
    return ap.parse_args()


opciones = leer_opciones()
RUTA_VIDEO = Path(opciones.video)
RUTA_MODELO = Path(opciones.modelo)
FPS_CNN = opciones.fps_cnn
FPS_MOVIMIENTO = opciones.fps_mov
UMBRAL_CORTE = opciones.umbral_corte
UMBRAL_CONFIANZA = opciones.umbral_confianza
UMBRAL_VIBRACION_PX = opciones.umbral_vibracion
VENTANA_VIBRACION_S = opciones.ventana_vibracion
FRACCION_VIBRACION = opciones.fraccion_vibracion
CARPETA_SALIDA = (Path(opciones.salida) if opciones.salida
                  else CARPETA_REPORTES / f"video_{RUTA_VIDEO.stem.replace(' ', '_')}")
CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)


# =====================================================================================================
# 2. LECTURA DEL VIDEO
# =====================================================================================================
def leer_frames(ruta: Path):
    """Lee el video una sola vez.

    A FPS_MOVIMIENTO guarda el frame en gris (320x180) y su histograma de color; uno de cada
    (FPS_MOVIMIENTO / FPS_CNN) de esos frames también se guarda preparado para la CNN.
    """
    captura = cv2.VideoCapture(str(ruta))
    if not captura.isOpened():
        raise SystemExit(f"No se pudo abrir el video: {ruta}")
    fps = captura.get(cv2.CAP_PROP_FPS) or 30.0
    cada_cuantos = max(1, int(round(FPS_MOVIMIENTO / FPS_CNN)))   # 10 / 2 = cada 5 mediciones, uno a la CNN
    tiempos, grises, histogramas, para_cnn, indice_cnn = [], [], [], [], []
    numero_frame, numero_medicion, siguiente_tiempo = 0, 0, 0.0
    while True:
        ok, frame = captura.read()
        if not ok:
            break
        if numero_frame + 1e-6 >= siguiente_tiempo:
            tiempos.append(numero_frame / fps)
            grises.append(a_gris(frame))
            histogramas.append(histograma_color(frame))
            if numero_medicion % cada_cuantos == 0:
                indice_cnn.append(numero_medicion)
                para_cnn.append(frame_a_entrada(quitar_bordes(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))))
            numero_medicion += 1
            siguiente_tiempo += fps / FPS_MOVIMIENTO
        numero_frame += 1
    captura.release()
    return (np.array(tiempos), np.stack(grises).astype(np.float32), histogramas,
            np.stack(para_cnn).astype(np.float32), np.array(indice_cnn), fps)


print("Leyendo video…", flush=True)
t_mov, gris, histogramas, X_cnn, indice_cnn, fps_video = leer_frames(RUTA_VIDEO)
duracion = t_mov[-1] if len(t_mov) else 0
print(f"  {len(t_mov)} frames a {FPS_MOVIMIENTO} fps, {duracion:.1f} s", flush=True)

# =====================================================================================================
# 3. CORTES DE ESCENA
# =====================================================================================================
# Dos señales: (a) cambia mucho la distribución de colores, o (b) hay un "pico" de diferencia entre dos
# frames seguidos que no se sostiene (un corte), a diferencia de un movimiento rápido continuo.
correlacion = np.array([1.0] + [cv2.compareHist(histogramas[i - 1], histogramas[i], cv2.HISTCMP_CORREL)
                                for i in range(1, len(histogramas))])
diferencia = np.r_[0.0, np.abs(np.diff(gris, axis=0)).mean(axis=(1, 2))]
diferencia_vecinos = np.maximum(np.r_[0.0, diferencia[:-1]], np.r_[diferencia[1:], 0.0])
es_pico = (diferencia > comun.PICO_DIFERENCIA) & (diferencia > comun.PICO_VECES_VECINOS * diferencia_vecinos)
cortes = [0.0] + [t_mov[i] for i in range(1, len(correlacion)) if correlacion[i] < UMBRAL_CORTE or es_pico[i]]
# Se juntan cortes muy cercanos (flashes, transiciones)
cortes_limpios = [cortes[0]]
for corte in cortes[1:]:
    if corte - cortes_limpios[-1] >= comun.SEPARACION_MIN_CORTES_S:
        cortes_limpios.append(corte)
escenas = list(zip(cortes_limpios, cortes_limpios[1:] + [duracion + 1 / FPS_MOVIMIENTO]))   # (inicio, fin)
print(f"  {len(escenas)} escenas", flush=True)

# =====================================================================================================
# 4. CNN POR FRAME (con TTA)
# =====================================================================================================
modelo = tf.keras.models.load_model(RUTA_MODELO)
ALTO_ENTRADA, ANCHO_ENTRADA = modelo.input_shape[1:3]
# Si el modelo trae un .json con sus clases (p. ej. cnn_7clases.json), se usan esas.
archivo_clases = RUTA_MODELO.with_suffix(".json")
if archivo_clases.exists():
    info = json.loads(archivo_clases.read_text())
    CLASES = info["classes"]
    NOMBRES = dict(zip(info["classes"], info["nombres"]))
NUMERO_CLASES = len(CLASES)
assert modelo.output_shape[-1] == NUMERO_CLASES, "el número de clases del modelo no coincide"
print(f"  modelo {RUTA_MODELO.name}: {', '.join(NOMBRES[c] for c in CLASES)}", flush=True)


def predecir_lote(lote):
    """Promedio de las 3 vistas de la TTA (original, espejo, recorte central), igual que evaluar.py."""
    return np.mean([modelo(tf.image.resize(v, (ALTO_ENTRADA, ANCHO_ENTRADA)), training=False).numpy()
                    for v in vistas_tta(lote)], axis=0)


probabilidades = np.concatenate([predecir_lote(X_cnn[i:i + TAMANO_LOTE_CNN])
                                 for i in range(0, len(X_cnn), TAMANO_LOTE_CNN)])
t_cnn = t_mov[indice_cnn]

# =====================================================================================================
# 5. VIBRACIÓN DE LA CÁMARA
# =====================================================================================================
# Desplazamiento de toda la imagen entre mediciones seguidas (correlación de fase).
ventana_hanning = cv2.createHanningWindow(comun.TAMANO_GRIS, cv2.CV_32F)
desplazamiento = np.zeros((len(gris), 2), np.float32)
for i in range(1, len(gris)):
    (dx, dy), _ = cv2.phaseCorrelate(gris[i - 1], gris[i], ventana_hanning)
    desplazamiento[i] = (dx, dy)
# "Sacudida": cuánto cambia el desplazamiento de una medición a la siguiente (aceleración aparente).
# Un paneo suave o un auto avanzando cambian poco; un sismo cambia de dirección muy rápido.
sacudida = np.r_[0, 0, np.sqrt((np.diff(desplazamiento[1:], axis=0) ** 2).sum(1))]
cerca_de_corte = np.zeros(len(t_mov), bool)
for corte in cortes_limpios[1:]:
    cerca_de_corte |= np.abs(t_mov - corte) < comun.IGNORAR_TRAS_CORTE_S
sacudida[cerca_de_corte] = 0   # el salto de imagen en un corte no es temblor

# Vibración informativa (mediana móvil de 1 s): va a frames.csv y al video anotado.
k = int(FPS_MOVIMIENTO * MEDIANA_VIBRACION_S)
vibracion = np.array([np.median(sacudida[max(0, i - k // 2): i + k // 2 + 1]) for i in range(len(sacudida))])

# Temblor: en una ventana de 2 s (que empieza de nuevo en cada escena), la fracción de mediciones con
# sacudida >= umbral. No se pide una racha sin cortes porque en un sismo real la imagen se barre o se
# congela por momentos y la racha se reiniciaba (en el video de prueba tardaba ~10 s en marcarlo).
mediciones_ventana = max(1, int(round(VENTANA_VIBRACION_S * FPS_MOVIMIENTO)))
sacudida_fuerte = sacudida >= UMBRAL_VIBRACION_PX
inicio_de_escena = np.searchsorted(t_mov, [inicio for inicio, _ in escenas])
fraccion_temblor = np.zeros(len(t_mov))
for a, b in zip(inicio_de_escena, list(inicio_de_escena[1:]) + [len(t_mov)]):
    for i in range(a, b):
        en_ventana = sacudida_fuerte[max(a, i - mediciones_ventana + 1): i + 1]
        fraccion_temblor[i] = en_ventana.mean() if len(en_ventana) >= mediciones_ventana // 2 else 0.0
tiembla = fraccion_temblor >= FRACCION_VIBRACION

# =====================================================================================================
# 6. DECISIÓN POR ESCENA
# =====================================================================================================
filas_escena = []
for inicio, fin in escenas:
    en_escena_cnn = (t_cnn >= inicio) & (t_cnn < fin)
    en_escena_mov = (t_mov >= inicio) & (t_mov < fin)
    prob = (probabilidades[en_escena_cnn].mean(0) if en_escena_cnn.any()
            else np.full(NUMERO_CLASES, 1 / NUMERO_CLASES))
    segundos_temblor = tiembla[en_escena_mov].sum() / FPS_MOVIMIENTO
    clase = CLASES[int(prob.argmax())]
    confianza = float(prob.max())
    if segundos_temblor > 0:
        etiqueta, seguro, motivo = "terremoto", True, f"sacudida de cámara durante {segundos_temblor:.1f} s"
    else:
        etiqueta, seguro = NOMBRES[clase], confianza >= UMBRAL_CONFIANZA
        motivo = (f"CNN, promedio de {int(en_escena_cnn.sum())} frames"
                  + ("" if seguro else f"; poco seguro ({confianza:.2f})"))
    filas_escena.append({"inicio_s": round(inicio, 2), "fin_s": round(min(fin, duracion), 2), "etiqueta": etiqueta,
                         "seguro": "sí" if seguro else "no", "confianza_cnn": round(confianza, 3),
                         "segundos_vibracion": round(segundos_temblor, 1), "motivo": motivo,
                         **{f"p_{NOMBRES[c]}": round(float(p), 3) for c, p in zip(CLASES, prob)}})

# =====================================================================================================
# 7. GUARDADO DE TABLAS
# =====================================================================================================
with (CARPETA_SALIDA / "escenas.csv").open("w", newline="") as archivo:
    escritor = csv.DictWriter(archivo, fieldnames=list(filas_escena[0]))
    escritor.writeheader()
    escritor.writerows(filas_escena)
with (CARPETA_SALIDA / "frames.csv").open("w", newline="") as archivo:
    escritor = csv.writer(archivo)
    escritor.writerow(["tiempo_s"] + [f"p_{NOMBRES[c]}" for c in CLASES] + ["prediccion_frame", "vibracion"])
    for t, p, i in zip(t_cnn, probabilidades, indice_cnn):
        escritor.writerow([round(t, 2)] + [round(float(x), 4) for x in p]
                          + [NOMBRES[CLASES[int(p.argmax())]], round(float(vibracion[i]), 2)])

print("\nEscenas detectadas:")
for e in filas_escena:
    print(f"  {e['inicio_s']:6.1f}–{e['fin_s']:6.1f} s  {e['etiqueta']:11s} ({e['motivo']})")

# =====================================================================================================
# 8. LÍNEA DE TIEMPO (gráfica)
# =====================================================================================================
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORES_GRAFICA = {"terremoto": "#c0392b", "inundación": "#2471a3", "tornado": "#7f8c8d",
                   "tornado/huracán": "#7f8c8d", "incendio": "#e67e22", "deslave": "#8c5a2b",
                   "sin desastre": "#58b05c", "tsunami": "#0b3d6b"}
fig, (ax_prob, ax_temblor, ax_decision) = plt.subplots(3, 1, figsize=(12, 6.5), sharex=True,
                                                       gridspec_kw={"height_ratios": [3, 1.6, 0.8]})
for c, p in zip(CLASES, probabilidades.T):
    ax_prob.plot(t_cnn, p, label=NOMBRES[c], color=COLORES_GRAFICA[NOMBRES[c]], lw=1.4)
ax_prob.set_ylabel("probabilidad CNN")
ax_prob.set_ylim(0, 1)
ax_prob.legend(loc="upper right", ncol=NUMERO_CLASES, fontsize=8, frameon=False)
ax_temblor.plot(t_mov, fraccion_temblor, color="#444", lw=1)
ax_temblor.axhline(FRACCION_VIBRACION, color="#c0392b", ls="--", lw=1)
ax_temblor.set_ylim(0, 1.05)
ax_temblor.set_ylabel("temblor\n(fracción en 2 s)")
for e in filas_escena:
    seguro = e["seguro"] == "sí"
    ax_decision.axvspan(e["inicio_s"], e["fin_s"], color=COLORES_GRAFICA[e["etiqueta"]], alpha=1.0 if seguro else 0.35,
                        hatch=None if seguro else "//")
    ax_decision.text((e["inicio_s"] + e["fin_s"]) / 2, 0.5, e["etiqueta"] + ("" if seguro else "?"),
                     ha="center", va="center", fontsize=8)
for ax in (ax_prob, ax_temblor):
    for inicio, _ in escenas[1:]:
        ax.axvline(inicio, color="#bbb", lw=0.6)
ax_decision.set_yticks([])
ax_decision.set_xlabel("tiempo (s)")
ax_decision.set_ylabel("decisión", rotation=0, ha="right", va="center")
fig.suptitle(f"Análisis de {RUTA_VIDEO.name}")
fig.tight_layout()
fig.savefig(CARPETA_SALIDA / "linea_tiempo.png", dpi=130)
plt.close(fig)

# =====================================================================================================
# 9. VIDEO ANOTADO
# =====================================================================================================
if not opciones.sin_video:
    print("Escribiendo video anotado…", flush=True)
    ancho, alto = TAMANO_VIDEO_ANOTADO
    temporal = CARPETA_SALIDA / "video_anotado_tmp.mp4"
    final = CARPETA_SALIDA / "video_anotado.mp4"
    captura = cv2.VideoCapture(str(RUTA_VIDEO))
    salida = cv2.VideoWriter(str(temporal), cv2.VideoWriter_fourcc(*"mp4v"), fps_video, (ancho, alto))
    numero_frame = 0
    while True:
        ok, frame = captura.read()
        if not ok:
            break
        t = numero_frame / fps_video
        escena = next((x for x in filas_escena if x["inicio_s"] <= t < x["fin_s"] + 1e-3), filas_escena[-1])
        j = max(min(int(np.searchsorted(t_cnn, t, side="right")) - 1, len(probabilidades) - 1), 0)  # último frame CNN
        frame = cv2.resize(frame, (ancho, alto))
        cv2.rectangle(frame, (0, 0), (ancho, ALTO_BARRA_TEXTO), (0, 0, 0), -1)
        titulo = f"Escena: {escena['etiqueta'].upper()}" + ("" if escena["seguro"] == "sí" else " (poco seguro)")
        cv2.putText(frame, titulo.translate(SIN_ACENTO), (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    COLORES_BGR[escena["etiqueta"]], 2, cv2.LINE_AA)
        vibracion_ahora = vibracion[min(int(t * FPS_MOVIMIENTO), len(vibracion) - 1)]
        detalle = (f"frame: {NOMBRES[CLASES[int(probabilidades[j].argmax())]]} {probabilidades[j].max():.2f}"
                   f" | vibracion {vibracion_ahora:.1f}")
        cv2.putText(frame, detalle.translate(SIN_ACENTO), (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (230, 230, 230), 1, cv2.LINE_AA)
        salida.write(frame)
        numero_frame += 1
    captura.release()
    salida.release()
    # OpenCV escribe mp4v; si hay ffmpeg se recodifica a H.264 (archivo más chico y compatible)
    comando = f'ffmpeg -v error -y -i "{temporal}" -c:v libx264 -crf 26 -pix_fmt yuv420p "{final}"'
    if shutil.which("ffmpeg") and os.system(comando) == 0:
        temporal.unlink()
    else:
        temporal.replace(final)  # sin ffmpeg se queda el mp4 de OpenCV (se ve bien, solo pesa más)

print(f"\nResultados en {CARPETA_SALIDA}")
