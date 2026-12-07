"""
Práctica 09 — Visión por Color y Seguimiento de Objetos con OpenCV (HSV).

Basada en https://ealcaraz85.github.io/IA.io/ (Visión por color OpenCV / Segmentación de color).
Ejecuta de forma determinista sobre escenas sintéticas y soporta --camara para cámara en vivo.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "salidas"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Rangos HSV del curso (Verde y Azul exactos del apunte; Rojo en dos bandas)
RANGOS_HSV = {
    "verde": [(np.array([35, 40, 40]), np.array([95, 255, 255]))],
    "azul": [(np.array([100, 150, 0]), np.array([140, 255, 255]))],
    "rojo": [
        (np.array([0, 120, 70]), np.array([10, 255, 255])),
        (np.array([170, 120, 70]), np.array([180, 255, 255])),
    ],
}


def crear_mascara_hsv(hsv: np.ndarray, color: str) -> np.ndarray:
    mask_total = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for bajo, alto in RANGOS_HSV[color]:
        mask_total = cv2.bitwise_or(mask_total, cv2.inRange(hsv, bajo, alto))
    # Filtrado morfológico igual al apunte (elimina ruido puntual)
    mask_total = cv2.erode(mask_total, None, iterations=2)
    mask_total = cv2.dilate(mask_total, None, iterations=2)
    return mask_total


def detectar_objeto_mayor(mask: np.ndarray, radio_min: float = 10.0):
    contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None
    mayor = max(contornos, key=cv2.contourArea)
    (x, y), radio = cv2.minEnclosingCircle(mayor)
    if radio < radio_min:
        return None
    return {"x": float(x), "y": float(y), "radio": float(radio), "area": float(cv2.contourArea(mayor))}


def renderizar_escena(
    pos_azul: tuple[int, int],
    pos_verde: tuple[int, int] = (140, 260),
    pos_rojo: tuple[int, int] = (490, 110),
    seed: int = 42,
) -> np.ndarray:
    """Genera un cuadro BGR 640x360 con fondo neutro, objetos de color y ruido suave."""
    rng = np.random.default_rng(seed)
    img = np.full((360, 640, 3), (232, 236, 240), dtype=np.uint8)
    # Cuadrícula suave de fondo
    for gx in range(0, 640, 40):
        cv2.line(img, (gx, 0), (gx, 360), (218, 222, 226), 1)
    for gy in range(0, 360, 40):
        cv2.line(img, (0, gy), (640, gy), (218, 222, 226), 1)

    # Objetos en BGR (OpenCV usa orden Blue, Green, Red)
    cv2.circle(img, pos_verde, 36, (45, 195, 55), -1)
    cv2.rectangle(img, (pos_rojo[0] - 35, pos_rojo[1] - 35), (pos_rojo[0] + 35, pos_rojo[1] + 35), (35, 35, 225), -1)
    cv2.circle(img, pos_azul, 28, (230, 85, 25), -1)

    # Ruido puntual (sal y pimienta) para validar la limpieza morfológica
    for _ in range(120):
        rx = int(rng.integers(0, 640))
        ry = int(rng.integers(0, 360))
        img[ry, rx] = (230, 85, 25)

    return img


def modo_camara():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la cámara (VideoCapture(0)).")
    print("Seguimiento de color AZUL en vivo. Presiona 'q' para salir.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask = crear_mascara_hsv(hsv, "azul")
            det = detectar_objeto_mayor(mask, radio_min=12.0)
            if det is not None:
                cv2.circle(frame, (int(det["x"]), int(det["y"])), int(det["radio"]), (0, 255, 255), 2)
                cv2.circle(frame, (int(det["x"]), int(det["y"])), 5, (0, 0, 255), -1)
            cv2.imshow("Seguimiento HSV (Azul)", frame)
            cv2.imshow("Mascara HSV", mask)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Práctica 09 — Visión por color HSV con OpenCV")
    parser.add_argument("--camara", action="store_true", help="Ejecutar seguimiento en vivo con webcam")
    args = parser.parse_args()

    if args.camara:
        modo_camara()
        return

    print("=" * 72)
    print("PRÁCTICA 09 — VISIÓN POR COLOR Y SEGUIMIENTO DE OBJETOS (OPENCV)")
    print("=" * 72)

    # --- 1. Segmentación multi-color en una escena estática ---
    print("\n[1] Segmentación multi-color HSV (Verde, Azul y Rojo)")
    escena = renderizar_escena(pos_azul=(320, 175), seed=42)
    hsv = cv2.cvtColor(escena, cv2.COLOR_BGR2HSV)

    detecciones_escena = {}
    mascaras = {}
    segmentadas = {}
    for color in ("verde", "azul", "rojo"):
        m = crear_mascara_hsv(hsv, color)
        det = detectar_objeto_mayor(m, radio_min=10.0)
        mascaras[color] = m
        segmentadas[color] = cv2.bitwise_and(escena, escena, mask=m)
        detecciones_escena[color] = det
        assert det is not None, f"No se detectó el objeto de color {color}"
        print(
            f"  Color {color:6s} -> centro=({det['x']:5.1f}, {det['y']:5.1f}) | "
            f"radio={det['radio']:4.1f}px | área={det['area']:6.1f}px²"
        )

    # Guardar figura de segmentación
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.8))
    axes[0, 0].imshow(cv2.cvtColor(escena, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("Escena original (BGR → RGB) con ruido puntual")
    axes[0, 1].imshow(cv2.cvtColor(segmentadas["verde"], cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title("Segmentación Verde HSV (35..95)")
    axes[1, 0].imshow(cv2.cvtColor(segmentadas["azul"], cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title("Segmentación Azul HSV (100..140)")
    axes[1, 1].imshow(cv2.cvtColor(segmentadas["rojo"], cv2.COLOR_BGR2RGB))
    axes[1, 1].set_title("Segmentación Rojo HSV (0..10 y 170..180)")
    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "segmentacion_hsv_colores.png", dpi=150)
    plt.close(fig)

    # --- 2. Seguimiento por color (20 cuadros de trayectoria) ---
    print("\n[2] Seguimiento de objeto azul en 20 cuadros (erode + dilate + findContours)")
    n_frames = 20
    tray_real = []
    tray_det = []
    errores = []
    ultimo_frame = None
    recorte_guardado = None

    for t in range(n_frames):
        gx = int(75 + t * 25)
        gy = int(180 + 85 * math.sin(t * 0.38))
        frame = renderizar_escena(pos_azul=(gx, gy), seed=100 + t)
        fhsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask_az = crear_mascara_hsv(fhsv, "azul")
        det = detectar_objeto_mayor(mask_az, radio_min=10.0)
        assert det is not None, f"Objeto azul perdido en cuadro {t}"

        tray_real.append((gx, gy))
        tray_det.append((det["x"], det["y"]))
        err = math.hypot(det["x"] - gx, det["y"] - gy)
        errores.append(err)

        if t == n_frames // 2:
            x, y, r = int(det["x"]), int(det["y"]), int(det["radio"])
            y0, y1 = max(0, y - r - 6), min(frame.shape[0], y + r + 6)
            x0, x1 = max(0, x - r - 6), min(frame.shape[1], x + r + 6)
            recorte_guardado = frame[y0:y1, x0:x1].copy()
            cv2.imwrite(str(OUT_DIR / "recorte_objeto_azul.png"), recorte_guardado)

        ultimo_frame = frame

    rmse_px = float(np.sqrt(np.mean(np.square(errores))))
    max_err_px = float(np.max(errores))
    print(f"  Cuadros rastreados con éxito: {len(tray_det)}/{n_frames}")
    print(f"  Error de seguimiento -> RMSE = {rmse_px:.2f} px | Máximo = {max_err_px:.2f} px")
    assert rmse_px < 3.0, "El seguimiento debe ser preciso (<3 px RMSE)"

    # Dibujar trayectoria sobre el último cuadro
    anotado = ultimo_frame.copy()
    for i in range(1, len(tray_det)):
        p1 = (int(tray_det[i - 1][0]), int(tray_det[i - 1][1]))
        p2 = (int(tray_det[i][0]), int(tray_det[i][1]))
        cv2.line(anotado, p1, p2, (0, 180, 255), 3)
    for px, py in tray_det:
        cv2.circle(anotado, (int(px), int(py)), 4, (0, 0, 255), -1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [3, 1]})
    axes[0].imshow(cv2.cvtColor(anotado, cv2.COLOR_BGR2RGB))
    rx, ry = zip(*tray_real)
    axes[0].plot(rx, ry, "k--", lw=1.4, label="Trayectoria real")
    axes[0].set_title(f"Seguimiento HSV del objeto azul (20 cuadros, RMSE={rmse_px:.2f} px)")
    axes[0].legend()
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(recorte_guardado, cv2.COLOR_BGR2RGB))
    axes[1].set_title("Recorte automático (ROI)")
    axes[1].axis("off")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "seguimiento_trayectoria.png", dpi=150)
    plt.close(fig)

    resumen = {
        "detecciones_escena_estatica": {
            c: {k: round(v, 2) for k, v in d.items()} for c, d in detecciones_escena.items()
        },
        "seguimiento_20_cuadros": {
            "cuadros_detectados": len(tray_det),
            "rmse_pixeles": round(rmse_px, 3),
            "error_max_pixeles": round(max_err_px, 3),
        },
    }
    resumen_path = OUT_DIR / "resumen.json"
    resumen_path.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResumen guardado en: {resumen_path}")


if __name__ == "__main__":
    main()
