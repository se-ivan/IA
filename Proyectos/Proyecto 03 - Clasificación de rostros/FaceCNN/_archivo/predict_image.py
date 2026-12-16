"""Clasifica rostros en una o varias imágenes con la CNN entrenada.

Equivalente a la celda final de predicción de CNN.ipynb, integrando detección
previa de rostros con Haar Cascade (o clasificación directa con --already-cropped).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from extract_faces import has_valid_eyes, load_eye_detector, load_haar_detector, square_crop

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+", help="Ruta(s) de imagen a evaluar")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "face_classifier.keras")
    parser.add_argument("--labels", type=Path, default=ROOT / "models" / "class_names.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "image_predictions")
    parser.add_argument("--already-cropped", action="store_true", help="Omitir Haar si la imagen ya es un recorte facial")
    parser.add_argument("--min-confidence", type=float, default=None)
    parser.add_argument("--min-face-size", type=int, default=72)
    parser.add_argument("--min-neighbors", type=int, default=7)
    parser.add_argument("--no-eye-check", action="store_true")
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model, compile=False)
    config = json.loads(args.labels.read_text(encoding="utf-8"))
    class_names: list[str] = config["classes"]
    display_names: dict[str, str] = config["display_names"]
    reject_classes = set(config.get("reject_classes", ["desconocido"]))
    threshold = (
        args.min_confidence
        if args.min_confidence is not None
        else float(config.get("minimum_confidence", 0.60))
    )
    height, width = config.get("input_size", [96, 96])
    input_size = (int(width), int(height))
    detector = None if args.already_cropped else load_haar_detector()
    eye_detector = None if (args.already_cropped or args.no_eye_check) else load_eye_detector()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for img_path in args.images:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            print(f"[ERROR] No se pudo leer: {img_path}")
            continue

        print(f"\nImagen: {img_path}")
        if args.already_cropped:
            rgb = cv2.cvtColor(cv2.resize(bgr, input_size), cv2.COLOR_BGR2RGB).astype(np.float32)
            probs = model.predict(np.stack([rgb, rgb[:, ::-1]]), verbose=0).mean(axis=0)  # TTA espejo
            idx = int(np.argmax(probs))
            conf = float(probs[idx])
            raw_label = class_names[idx]
            is_known = raw_label not in reject_classes and conf >= threshold
            pred = display_names[raw_label] if is_known else "No identificado"
            print(f"  Predicción: {pred} ({conf * 100:.1f}%)")
            for c, p in zip(class_names, probs):
                print(f"    {display_names[c]}: {p * 100:.1f}%")
            continue

        gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        faces = detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=args.min_neighbors, minSize=(args.min_face_size, args.min_face_size)
        )
        valid_faces = [
            f for f in faces
            if eye_detector is None or has_valid_eyes(gray, f, eye_detector)
        ]
        if len(valid_faces) == 0:
            print("  No se detectaron rostros frontales con Haar Cascade.")
            continue

        annotated = bgr.copy()
        for face_i, (x, y, w, h) in enumerate(valid_faces, start=1):
            crop = square_crop(bgr, (x, y, w, h), output_size=input_size)
            if crop is None:
                continue
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
            probs = model.predict(np.stack([rgb, rgb[:, ::-1]]), verbose=0).mean(axis=0)  # TTA espejo
            idx = int(np.argmax(probs))
            conf = float(probs[idx])
            raw_label = class_names[idx]
            is_known = raw_label not in reject_classes and conf >= threshold
            pred = display_names[raw_label] if is_known else "No identificado"
            color = (40, 200, 60) if pred != "No identificado" else (0, 165, 255)
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                annotated, f"{pred} ({conf * 100:.0f}%)", (x, max(22, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
            )
            print(f"  Rostro #{face_i} ({x},{y},{w}x{h}): {pred} ({conf * 100:.1f}%)")
            for c, p in zip(class_names, probs):
                print(f"    {display_names[c]}: {p * 100:.1f}%")

        out_path = args.output_dir / f"pred_{img_path.name}"
        cv2.imwrite(str(out_path), annotated)
        print(f"  Guardado en: {out_path}")


if __name__ == "__main__":
    main()
