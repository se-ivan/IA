"""Reconocimiento facial en tiempo real con la cámara web.

Flujo por fotograma:
  1. Haar Cascade detecta rostros (en escala de grises, funciona igual en B/N).
  2. Cada rostro se recorta a 96x96 y la CNN lo clasifica (promediando con su espejo).
  3. Triple compuerta anti-falsos positivos: la clase no es 'desconocido', la confianza
     y el margen son altos, y el embedding se parece al centroide de esa persona.
  4. Votación temporal: se confirma a la persona tras varios fotogramas consistentes
     y se mantiene ~1.8 s para que la etiqueta no parpadee.

Uso:
  python src/camara.py                 # cámara 0, [Q] o ESC para salir
  python src/camara.py --espejo        # voltear como espejo
  python src/camara.py --diagnostico   # muestra clase, confianza y qué filtro rechaza
  python src/camara.py --video ruta.mp4 --sin-ventana   # probar con un video
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont

from extract_faces import load_haar_detector, square_crop

ROOT = Path(__file__).resolve().parents[1]

# Umbrales (perfil "Normal" del proyecto)
CONFIANZA_MIN = 0.72      # probabilidad mínima de la CNN para confirmar
MARGEN_MIN = 0.22         # diferencia mínima entre la 1a y 2a clase
VOTOS_CONFIRMAR = 6       # detecciones consistentes en ~0.9 s para confirmar
VENTANA_SEG = 0.9
RETENCION_SEG = 1.8       # cuánto se mantiene el nombre si se pierde el rostro
ROSTRO_MIN_PX = 34

# Fuentes con acentos (UTF-8). cv2.putText no dibuja "á", "é", "ñ"...; PIL sí.
_FUENTES = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
_cache_fuentes: dict[int, ImageFont.ImageFont] = {}


def _fuente(tam: int):
    if tam not in _cache_fuentes:
        for ruta in _FUENTES:
            if Path(ruta).is_file():
                _cache_fuentes[tam] = ImageFont.truetype(ruta, tam)
                break
        else:
            _cache_fuentes[tam] = ImageFont.load_default(size=tam)
    return _cache_fuentes[tam]


def poner_texto(frame, textos):
    """Dibuja [(texto, (x, y), tamaño, color_bgr)] con soporte UTF-8 en una sola pasada."""
    if not textos:
        return frame
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    dibujo = ImageDraw.Draw(img)
    for texto, (x, y), tam, (b, g, r) in textos:
        dibujo.text((x, y), texto, font=_fuente(tam), fill=(r, g, b))
    frame[:] = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    return frame


def cargar_modelo(model_path: Path, labels_path: Path):
    base = tf.keras.models.load_model(model_path, compile=False)
    modelo = tf.keras.Model(
        base.input,
        [base.get_layer("global_avg_pool").output, base.get_layer("dense_lrelu").output, base.output],
    )
    cfg = json.loads(labels_path.read_text(encoding="utf-8"))
    cfg["gap_centroids"] = {k: np.asarray(v, np.float32) for k, v in cfg.get("gap_centroids", {}).items()}
    cfg["dense_centroids"] = {k: np.asarray(v, np.float32) for k, v in cfg.get("dense_centroids", {}).items()}
    return modelo, cfg


def detectar_rostros(frame, detector, ancho_max: int = 960):
    h, w = frame.shape[:2]
    escala = min(1.0, ancho_max / float(w))
    peq = cv2.resize(frame, (int(w * escala), int(h * escala))) if escala < 1.0 else frame
    gris = cv2.equalizeHist(cv2.cvtColor(peq, cv2.COLOR_BGR2GRAY))
    lado = max(24, int(ROSTRO_MIN_PX * escala))
    cajas = detector.detectMultiScale(gris, scaleFactor=1.08, minNeighbors=5, minSize=(lado, lado))
    return [tuple(int(v / escala) for v in c) for c in cajas]


def clasificar(frame, cajas, modelo, cfg):
    """Devuelve [(caja, nombre_o_None, confianza)] aplicando la triple compuerta."""
    recortes, validas = [], []
    for caja in cajas:
        r = square_crop(frame, caja)
        if r is not None:
            recortes.append(cv2.cvtColor(r, cv2.COLOR_BGR2RGB).astype(np.float32))
            validas.append(caja)
    if not recortes:
        return []
    lote = np.stack(recortes)
    n = len(lote)
    salidas = modelo.predict(np.concatenate([lote, lote[:, :, ::-1]]), verbose=0)
    gap, dense, probs = [(o[:n] + o[n:]) / 2.0 for o in salidas]  # TTA con espejo
    gap /= np.linalg.norm(gap, axis=1, keepdims=True) + 1e-8
    dense /= np.linalg.norm(dense, axis=1, keepdims=True) + 1e-8

    resultados = []
    for caja, g, d, p in zip(validas, gap, dense, probs):
        orden = np.argsort(p)[::-1]
        clase = cfg["classes"][orden[0]]
        conf = float(p[orden[0]])
        margen = conf - float(p[orden[1]])
        sim_g = float(g @ cfg["gap_centroids"][clase]) if clase in cfg["gap_centroids"] else 1.0
        sim_d = float(d @ cfg["dense_centroids"][clase]) if clase in cfg["dense_centroids"] else 1.0
        # Primer filtro que falla (None = aceptado)
        if clase in cfg.get("reject_classes", ["desconocido"]):
            falla = "clase desconocido"
        elif conf < CONFIANZA_MIN:
            falla = f"confianza<{CONFIANZA_MIN:.2f}"
        elif margen < MARGEN_MIN:
            falla = f"margen<{MARGEN_MIN:.2f}"
        elif sim_g < cfg.get("minimum_gap_similarity", 0.78):
            falla = "similitud GAP baja"
        elif sim_d < cfg.get("minimum_dense_similarity", 0.74):
            falla = "similitud Dense baja"
        else:
            falla = None
        nombre = cfg["display_names"][clase] if falla is None else None
        diag = {
            "clase": cfg["display_names"][clase], "conf": conf, "margen": margen,
            "sim_g": sim_g, "sim_d": sim_d, "falla": falla,
            "top3": [(cfg["display_names"][cfg["classes"][i]], float(p[i])) for i in orden[:3]],
        }
        resultados.append((caja, nombre, conf, diag))
    return resultados


class Votacion:
    """Confirma una persona tras varios votos y la retiene un momento (anti-parpadeo)."""

    def __init__(self) -> None:
        self.votos: deque[tuple[float, str | None]] = deque()
        self.persona: str | None = None
        self.conf = 0.0
        self.ultimo_visto = -1e9

    def actualizar(self, t: float, nombre: str | None, conf: float) -> str | None:
        self.votos.append((t, nombre))
        while self.votos and self.votos[0][0] < t - VENTANA_SEG:
            self.votos.popleft()
        conteo = Counter(n for _, n in self.votos if n is not None)
        if conteo:
            ganador, cuantos = conteo.most_common(1)[0]
            if cuantos >= VOTOS_CONFIRMAR and cuantos >= 0.5 * len(self.votos):
                self.persona = ganador
        if nombre is not None and nombre == self.persona:
            self.ultimo_visto = t
            self.conf = 0.35 * conf + 0.65 * self.conf if self.conf else conf
        if self.persona is not None and t - self.ultimo_visto > RETENCION_SEG:
            self.persona, self.conf = None, 0.0
            self.votos.clear()
        return self.persona


def dibujar(frame, resultados, persona, conf, diagnostico=False):
    h, w = frame.shape[:2]
    textos = []
    for (x, y, bw, bh), nombre, _, diag in resultados:
        ok = persona is not None and nombre == persona
        color = (40, 210, 70) if ok else (150, 150, 150)
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2 if ok else 1)
        if diagnostico:
            estado = "OK" if diag["falla"] is None else diag["falla"]
            lineas = [
                f"{diag['clase']} {diag['conf'] * 100:.0f}% (margen {diag['margen'] * 100:.0f}%)",
                f"sim GAP {diag['sim_g']:.2f} / Dense {diag['sim_d']:.2f}",
                f"-> {estado}",
            ]
            cv2.rectangle(frame, (x, y + bh + 2), (x + max(bw, 300), y + bh + 70), (20, 20, 20), -1)
            col = (80, 230, 90) if diag["falla"] is None else (60, 170, 255)
            for i, linea in enumerate(lineas):
                textos.append((linea, (x + 5, y + bh + 5 + i * 21), 17, col))
    texto = f"{persona} ({conf * 100:.0f}%)" if persona else "Nadie reconocido"
    fondo = (24, 130, 48) if persona else (38, 38, 44)
    cv2.rectangle(frame, (0, 0), (w, 50), fondo, -1)
    textos.append((texto, (14, 10), 30, (255, 255, 255)))
    return poner_texto(frame, textos)


def main() -> None:
    global CONFIANZA_MIN
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camara", type=int, default=0, help="Índice de la cámara web")
    ap.add_argument("--video", type=Path, default=None, help="Usar un video en lugar de la cámara")
    ap.add_argument("--espejo", action="store_true", help="Voltear la imagen como espejo")
    ap.add_argument("--sin-ventana", action="store_true", help="No abrir ventana (pruebas)")
    ap.add_argument("--confianza", type=float, default=None, help=f"Confianza mínima (por defecto {CONFIANZA_MIN})")
    ap.add_argument("--diagnostico", action="store_true", help="Muestra clase, confianza, similitudes y qué filtro rechaza")
    ap.add_argument("--modelo", type=Path, default=ROOT / "models" / "face_classifier.keras")
    ap.add_argument("--etiquetas", type=Path, default=ROOT / "models" / "class_names.json")
    args = ap.parse_args()

    if args.confianza is not None:
        CONFIANZA_MIN = args.confianza
    modelo, cfg = cargar_modelo(args.modelo, args.etiquetas)
    detector = load_haar_detector()
    if args.video is not None:
        cap = cv2.VideoCapture(str(args.video))
    elif platform.system() == "Darwin":
        cap = cv2.VideoCapture(args.camara, cv2.CAP_AVFOUNDATION)
    else:
        cap = cv2.VideoCapture(args.camara)
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la cámara. En macOS revisa Ajustes > Privacidad y Seguridad > Cámara.")
    if args.video is None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30.0

    votacion = Votacion()
    resumen: Counter[str] = Counter()
    anterior = "__inicio__"
    n = 0
    print("Cámara iniciada. [Q] o ESC para salir.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if args.espejo:
                frame = cv2.flip(frame, 1)
            t = n / fps_video if args.video is not None else time.monotonic()
            resultados = clasificar(frame, detectar_rostros(frame, detector), modelo, cfg)
            conocidos = [r for r in resultados if r[1] is not None]
            mejor = max(conocidos, key=lambda r: r[0][2] * r[0][3]) if conocidos else (None, None, 0.0, None)
            if args.diagnostico and resultados and n % 15 == 0:
                d = max(resultados, key=lambda r: r[0][2] * r[0][3])[3]
                top = ", ".join(f"{c} {p * 100:.0f}%" for c, p in d["top3"])
                print(f"[DIAG] {top} | margen {d['margen']:.2f} | GAP {d['sim_g']:.2f} Dense {d['sim_d']:.2f} "
                      f"| rostro {max(resultados, key=lambda r: r[0][2])[0][2]}px | {d['falla'] or 'ACEPTADO'}")
            persona = votacion.actualizar(t, mejor[1], mejor[2])
            resumen[persona or "Nadie reconocido"] += 1
            if persona != anterior:
                print(f"[RECONOCIDO] {persona}" if persona else "[SIN COINCIDENCIA] Nadie reconocido")
                anterior = persona
            n += 1
            if not args.sin_ventana:
                cv2.imshow("FaceCNN - Camara", dibujar(frame, resultados, persona, votacion.conf, args.diagnostico))
                if cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows() if not args.sin_ventana else None
    if args.sin_ventana:
        print(f"Resumen ({n} fotogramas): {dict(resumen)}")


if __name__ == "__main__":
    main()
