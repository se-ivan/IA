"""Detecta rostros con Haar Cascade y clasifica cada cara con la CNN entrenada.

Soporta videos locales (guardando video anotado, CSV y captura de vista previa)
así como pruebas en vivo desde la cámara web con --camera 0.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from extract_faces import has_valid_eyes, load_eye_detector, load_haar_detector, square_crop

ROOT = Path(__file__).resolve().parents[1]


def annotate_frame(
    frame: np.ndarray,
    detector: cv2.CascadeClassifier,
    eye_detector: cv2.CascadeClassifier | None,
    model: tf.keras.Model,
    class_names: list[str],
    display_names: dict[str, str],
    reject_classes: set[str],
    input_size: tuple[int, int],
    confidence_threshold: float,
    min_face_size: int,
    min_neighbors: int = 7,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=min_neighbors,
        minSize=(min_face_size, min_face_size),
    )
    detections: list[dict[str, object]] = []
    crops_rgb: list[np.ndarray] = []
    valid_boxes: list[tuple[int, int, int, int]] = []

    for x, y, w, h in faces:
        if eye_detector is not None and not has_valid_eyes(gray, (x, y, w, h), eye_detector):
            continue
        crop = square_crop(frame, (x, y, w, h), output_size=input_size)
        if crop is None:
            continue
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
        crops_rgb.append(rgb)
        valid_boxes.append((int(x), int(y), int(w), int(h)))

    if crops_rgb:
        batch = np.stack(crops_rgb, axis=0)
        # TTA: promedio del rostro y su espejo -> predicción más estable entre fotogramas
        probs_batch = (model.predict(batch, verbose=0) + model.predict(batch[:, :, ::-1], verbose=0)) / 2.0
        for (x, y, w, h), probs in zip(valid_boxes, probs_batch):
            class_idx = int(np.argmax(probs))
            confidence = float(probs[class_idx])
            raw_label = class_names[class_idx]
            is_known = raw_label not in reject_classes and confidence >= confidence_threshold
            label = display_names[raw_label] if is_known else "No identificado"
            color = (40, 200, 60) if label != "No identificado" else (0, 165, 255)
            text = f"{label} ({confidence * 100:.0f}%)"

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ty = max(th + 8, y - 6)
            cv2.rectangle(frame, (x, ty - th - 6), (x + tw + 6, ty + 4), color, -1)
            cv2.putText(frame, text, (x + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 15, 15), 2)

            detections.append({
                "x": x, "y": y, "width": w, "height": h,
                "class": label,
                "raw_class": raw_label,
                "confidence": round(confidence, 6),
            })

    return frame, detections


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, nargs="?", default=None, help="Ruta de un video local")
    parser.add_argument("--camera", type=int, default=None, help="Índice de cámara web (ej. 0) para prueba en vivo")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "face_classifier.keras")
    parser.add_argument("--labels", type=Path, default=ROOT / "models" / "class_names.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "annotated.mp4")
    parser.add_argument("--preview-image", type=Path, default=None, help="Guarda un fotograma anotado como PNG/JPG")
    parser.add_argument("--min-confidence", type=float, default=None)
    parser.add_argument("--min-face-size", type=int, default=72)
    parser.add_argument("--min-neighbors", type=int, default=7)
    parser.add_argument("--no-eye-check", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0, help="Límite opcional de fotogramas a procesar (0 = todos)")
    parser.add_argument("--cascade", type=str, default="haarcascade_frontalface_alt2.xml")
    args = parser.parse_args()

    if args.camera is None and args.video is None:
        parser.error("Debes proporcionar la ruta a un video o usar --camera 0")
    if args.min_confidence is not None and not 0 <= args.min_confidence <= 1:
        parser.error("--min-confidence debe estar entre 0 y 1")
    if not args.model.is_file() or not args.labels.is_file():
        parser.error("No se encontró el modelo entrenado. Ejecuta primero src/train_cnn.py")

    model = tf.keras.models.load_model(args.model, compile=False)
    config = json.loads(args.labels.read_text(encoding="utf-8"))
    class_names: list[str] = config["classes"]
    display_names: dict[str, str] = config["display_names"]
    reject_classes = set(config.get("reject_classes", ["desconocido"]))
    confidence_threshold = (
        args.min_confidence
        if args.min_confidence is not None
        else float(config.get("minimum_confidence", 0.60))
    )
    height, width = config.get("input_size", [96, 96])
    input_size = (int(width), int(height))
    detector = load_haar_detector(args.cascade)
    eye_detector = None if args.no_eye_check else load_eye_detector()

    if args.camera is not None:
        capture = cv2.VideoCapture(args.camera)
        if not capture.isOpened():
            raise RuntimeError(f"No se pudo abrir la cámara {args.camera}")
        print("Cámara activa. Presiona ESC o 'q' para salir.")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            annotated, _ = annotate_frame(
                frame, detector, eye_detector, model, class_names, display_names,
                reject_classes, input_size, confidence_threshold, args.min_face_size, args.min_neighbors,
            )
            cv2.imshow("FaceCNN — Detección y clasificación en vivo", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
        capture.release()
        cv2.destroyAllWindows()
        return

    if not args.video.is_file():
        parser.error(f"No existe el video: {args.video}")

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError(f"No se pudo abrir: {args.video}")

    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 25.0
    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    csv_path = args.output.with_suffix(".csv")
    writer = cv2.VideoWriter(
        str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame_width, frame_height)
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"No se pudo crear el video de salida: {args.output}")

    records: list[dict[str, object]] = []
    class_counter: Counter[str] = Counter()
    best_preview_frame: np.ndarray | None = None
    best_preview_conf = -1.0
    frame_index = 0

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        annotated, detections = annotate_frame(
            frame, detector, eye_detector, model, class_names, display_names,
            reject_classes, input_size, confidence_threshold, args.min_face_size, args.min_neighbors,
        )
        for det in detections:
            class_counter[str(det["class"])] += 1
            if float(det["confidence"]) > best_preview_conf:
                best_preview_conf = float(det["confidence"])
                best_preview_frame = annotated.copy()
            records.append({
                "frame": frame_index,
                "timestamp_sec": round(frame_index / fps, 3),
                **det,
            })
        writer.write(annotated)
        frame_index += 1
        if args.max_frames and frame_index >= args.max_frames:
            break

    capture.release()
    writer.release()

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        columns = ["frame", "timestamp_sec", "x", "y", "width", "height", "class", "raw_class", "confidence"]
        csv_writer = csv.DictWriter(file, fieldnames=columns)
        csv_writer.writeheader()
        csv_writer.writerows(records)

    if args.preview_image is not None and best_preview_frame is not None:
        args.preview_image.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.preview_image), best_preview_frame)
        print(f"Vista previa anotada: {args.preview_image}")

    print(f"Video anotado: {args.output}")
    print(f"Predicciones CSV: {csv_path} ({len(records)} rostros en {frame_index} fotogramas)")
    if class_counter:
        print("Conteo por clase detectada:")
        for cls_name, count in class_counter.most_common():
            pct = 100.0 * count / max(1, len(records))
            print(f"  - {cls_name}: {count} ({pct:.1f}%)")


if __name__ == "__main__":
    main()
