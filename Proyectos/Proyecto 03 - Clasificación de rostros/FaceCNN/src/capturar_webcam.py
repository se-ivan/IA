"""Graba un video de una persona con la webcam para agregarla o mejorar su reconocimiento.

El modelo reconoce mejor cuando entrena con la MISMA cámara con la que se usa en vivo.
Durante la grabación: mueve la cabeza (izquierda, derecha, arriba, abajo), acércate y
aléjate, quítate/ponte lentes y, si puedes, cambia la luz (lámpara, ventana, luz apagada).

Uso:
  python src/capturar_webcam.py --clase ivan --segundos 60
  python src/agregar_persona.py --clase ivan --nombre "Iván" --segmentos 6 --cada 2
  python src/train_cnn.py --epochs 80
"""
from __future__ import annotations

import argparse
import platform
import time
from datetime import datetime
from pathlib import Path

import cv2

from camara import detectar_rostros, poner_texto
from extract_faces import load_haar_detector

ROOT = Path(__file__).resolve().parents[1]
CONSEJOS = [
    "Mira al frente",
    "Gira la cabeza a la izquierda y derecha",
    "Mira un poco arriba y abajo",
    "Acércate y aléjate de la cámara",
    "Cambia la luz: lámpara, ventana o más oscuro",
    "Sonríe con naturalidad",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clase", required=True, help="Carpeta de la persona, ej. ivan")
    ap.add_argument("--segundos", type=int, default=60)
    ap.add_argument("--camara", type=int, default=0)
    args = ap.parse_args()

    out_dir = ROOT / "data" / "videos" / args.clase
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.clase}_webcam_{datetime.now():%Y%m%d_%H%M%S}.mp4"

    cap = cv2.VideoCapture(args.camara, cv2.CAP_AVFOUNDATION) if platform.system() == "Darwin" else cv2.VideoCapture(args.camara)
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la cámara (revisa permisos de Cámara en Ajustes).")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("La cámara no entregó imagen.")
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    detector = load_haar_detector()

    print("Grabando… [Q] para terminar antes.")
    inicio = time.monotonic()
    con_rostro = total = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = time.monotonic() - inicio
        if t >= args.segundos:
            break
        writer.write(frame)  # se guarda el fotograma limpio, sin dibujos
        total += 1
        vista = frame.copy()
        cajas = detectar_rostros(vista, detector)
        con_rostro += bool(cajas)
        for x, y, bw, bh in cajas:
            cv2.rectangle(vista, (x, y), (x + bw, y + bh), (40, 210, 70), 2)
        consejo = CONSEJOS[int(t // 10) % len(CONSEJOS)]
        cv2.rectangle(vista, (0, 0), (w, 60), (30, 30, 30), -1)
        poner_texto(vista, [
            (f"REC {int(args.segundos - t)} s  |  {consejo}", (14, 14), 28, (255, 255, 255)),
            (f"Rostro detectado en {con_rostro * 100 // max(1, total)}% de los cuadros", (14, h - 36), 22, (200, 255, 200)),
        ])
        cv2.imshow("Captura de rostro", vista)
        if cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")):
            break
    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"Video guardado: {out_path} ({total} cuadros, rostro en {con_rostro * 100 // max(1, total)}%)")
    print(f"Siguiente: python src/agregar_persona.py --clase {args.clase} --nombre \"<Nombre>\" --segmentos 6 --cada 2")


if __name__ == "__main__":
    main()
