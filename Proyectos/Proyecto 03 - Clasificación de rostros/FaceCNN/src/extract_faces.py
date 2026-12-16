"""Extrae recortes faciales de videos locales usando Haar Cascade (OpenCV).

Separa cada video en fotogramas muestreados, detecta el rostro frontal dominante,
verifica presencia de ojos (opcional, compatible con lentes) y nitidez, y guarda
imágenes RGB cuadradas organizadas por clase y video junto con metadata.csv
y una hoja de contacto visual para inspección.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from cnn_model import IMAGE_SIZE

ROOT = Path(__file__).resolve().parents[1]
LABELS_PATH = Path(__file__).with_name("labels.json")
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def load_haar_detector(cascade_name: str = "haarcascade_frontalface_alt2.xml") -> cv2.CascadeClassifier:
    cascade_path = Path(cv2.data.haarcascades) / cascade_name
    if not cascade_path.is_file():
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError(f"No se pudo cargar el detector Haar: {cascade_path}")
    return detector


def load_eye_detector() -> cv2.CascadeClassifier:
    for name in ("haarcascade_eye_tree_eyeglasses.xml", "haarcascade_eye.xml"):
        path = Path(cv2.data.haarcascades) / name
        if path.is_file():
            det = cv2.CascadeClassifier(str(path))
            if not det.empty():
                return det
    raise RuntimeError("No se pudo cargar el detector Haar de ojos")


def square_crop(
    image: np.ndarray,
    box: tuple[int, int, int, int],
    margin: float = 0.18,
    output_size: tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray | None:
    x, y, width, height = [int(v) for v in box]
    side = int(max(width, height) * (1.0 + 2.0 * margin))
    if side <= 0:
        return None
    center_x, center_y = x + width // 2, y + height // 2
    x1 = max(0, center_x - side // 2)
    y1 = max(0, center_y - side // 2)
    x2 = min(image.shape[1], x1 + side)
    y2 = min(image.shape[0], y1 + side)
    x1 = max(0, x2 - side)
    y1 = max(0, y2 - side)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 24 or crop.shape[1] < 24:
        return None
    interp = cv2.INTER_CUBIC if min(crop.shape[0], crop.shape[1]) < output_size[0] else cv2.INTER_AREA
    return cv2.resize(crop, output_size, interpolation=interp)


def blur_score(bgr_image: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def has_valid_eyes(
    gray_frame: np.ndarray,
    face_box: tuple[int, int, int, int],
    eye_detector: cv2.CascadeClassifier,
) -> bool:
    x, y, w, h = [int(v) for v in face_box]
    upper_roi = gray_frame[y : y + int(h * 0.65), x : x + w]
    if upper_roi.size == 0:
        return False
    min_eye = max(12, int(w * 0.12))
    eyes = eye_detector.detectMultiScale(
        upper_roi, scaleFactor=1.1, minNeighbors=3, minSize=(min_eye, min_eye)
    )
    return len(eyes) >= 1


def save_contact_sheet(
    records: list[dict[str, object]],
    labels: dict[str, str],
    output_path: Path,
    samples_per_class: int = 8,
) -> None:
    if not records:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    class_keys = list(labels.keys())
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(
        len(class_keys),
        samples_per_class,
        figsize=(samples_per_class * 1.9, len(class_keys) * 2.2),
    )
    if len(class_keys) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, cls in enumerate(class_keys):
        cls_records = [r for r in records if r["label"] == cls]
        by_video: dict[str, list[dict[str, object]]] = {}
        for r in cls_records:
            by_video.setdefault(str(r["video_id"]), []).append(r)
        picked: list[dict[str, object]] = []
        video_ids = sorted(by_video.keys())
        round_idx = 0
        while len(picked) < samples_per_class and video_ids:
            added = False
            for vid in video_ids:
                bucket = by_video[vid]
                if round_idx < len(bucket):
                    idx = len(bucket) // 2 if round_idx == 0 else int(rng.integers(0, len(bucket)))
                    picked.append(bucket[idx])
                    added = True
                    if len(picked) >= samples_per_class:
                        break
            if not added:
                break
            round_idx += 1

        for col in range(samples_per_class):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(picked):
                img_path = ROOT / str(picked[col]["path"])
                bgr = cv2.imread(str(img_path))
                if bgr is not None:
                    ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                src_name = Path(str(picked[col]["source_video"])).stem
                short_tag = src_name.replace(cls + "_", "")[:16]
                if col == 0:
                    ax.set_title(f"{labels[cls]}\n{short_tag}", fontsize=8, fontweight="bold")
                else:
                    ax.set_title(short_tag, fontsize=7.5)

    fig.suptitle("Muestra de rostros extraídos por clase (Haar Cascade + filtro de ojos)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, default=ROOT / "data" / "videos")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "faces")
    parser.add_argument("--sample-seconds", type=float, default=0.35)
    parser.add_argument("--min-face-size", type=int, default=72)
    parser.add_argument("--min-neighbors", type=int, default=7)
    parser.add_argument("--min-blur", type=float, default=35.0, help="Umbral mínimo de nitidez (varianza Laplaciana)")
    parser.add_argument("--max-faces-per-video", type=int, default=120)
    parser.add_argument("--cascade", type=str, default="haarcascade_frontalface_alt2.xml")
    parser.add_argument("--no-eye-check", action="store_true", help="Desactiva verificación de ojos")
    parser.add_argument("--clean", action="store_true", help="Limpia recortes anteriores antes de extraer")
    args = parser.parse_args()

    if args.sample_seconds <= 0:
        parser.error("--sample-seconds debe ser mayor que 0")

    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    detector = load_haar_detector(args.cascade)
    eye_detector = None if args.no_eye_check else load_eye_detector()

    if args.clean and args.output.exists():
        for child in args.output.iterdir():
            if child.name == ".gitkeep":
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()

    args.output.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    videos_seen = 0

    for label in labels:
        if label == "desconocido":
            continue
        class_dir = args.videos / label
        if not class_dir.exists():
            print(f"[AVISO] Falta carpeta de entrada: {class_dir}")
            continue
        videos = sorted(
            p for p in class_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        )
        print(f"\n=== Clase: {labels[label]} ({label}) — {len(videos)} video(s) ===")
        for video in videos:
            videos_seen += 1
            relative_video = video.relative_to(args.videos).as_posix()
            video_id = f"{label}__{hashlib.sha1(relative_video.encode('utf-8')).hexdigest()[:10]}"
            output_dir = args.output / label / video_id
            output_dir.mkdir(parents=True, exist_ok=True)

            capture = cv2.VideoCapture(str(video))
            if not capture.isOpened():
                print(f"  [ERROR] No se pudo abrir: {video}")
                continue

            fps = float(capture.get(cv2.CAP_PROP_FPS))
            if not fps or fps <= 0:
                fps = 30.0
            frame_step = max(1, round(fps * args.sample_seconds))
            frame_index = 0
            saved = 0
            skipped_quality = 0

            while True:
                if frame_index % frame_step != 0:
                    if not capture.grab():
                        break
                    frame_index += 1
                    continue

                ok, frame = capture.read()
                if not ok:
                    break

                gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                faces = detector.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=args.min_neighbors,
                    minSize=(args.min_face_size, args.min_face_size),
                )
                if len(faces):
                    face = max(faces, key=lambda b: int(b[2]) * int(b[3]))
                    if eye_detector is not None and not has_valid_eyes(gray, face, eye_detector):
                        skipped_quality += 1
                    else:
                        crop = square_crop(frame, face, output_size=IMAGE_SIZE)
                        if crop is not None:
                            sharpness = blur_score(crop)
                            if sharpness < args.min_blur:
                                skipped_quality += 1
                            else:
                                filename = f"frame_{frame_index:08d}.jpg"
                                out_path = output_dir / filename
                                if cv2.imwrite(str(out_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                                    x, y, width, height = [int(v) for v in face]
                                    try:
                                        stored_path = out_path.resolve().relative_to(ROOT).as_posix()
                                    except ValueError:
                                        stored_path = str(out_path.resolve())
                                    records.append({
                                        "path": stored_path,
                                        "label": label,
                                        "video_id": video_id,
                                        "source_video": relative_video,
                                        "frame_index": frame_index,
                                        "timestamp_sec": round(frame_index / fps, 3),
                                        "x": x,
                                        "y": y,
                                        "width": width,
                                        "height": height,
                                        "sharpness": round(sharpness, 2),
                                    })
                                    saved += 1
                                    if args.max_faces_per_video and saved >= args.max_faces_per_video:
                                        break
                frame_index += 1
            capture.release()
            print(
                f"  {video.name}: {saved} rostros guardados "
                f"(filtrados: {skipped_quality}, fotogramas: {frame_index})"
            )

    metadata_path = args.output / "metadata.csv"
    fieldnames = [
        "path", "label", "video_id", "source_video", "frame_index",
        "timestamp_sec", "x", "y", "width", "height", "sharpness",
    ]
    with metadata_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    sheet_path = ROOT / "reports" / "dataset_samples.png"
    save_contact_sheet(records, labels, sheet_path)

    print(f"\nResumen: {videos_seen} videos revisados | {len(records)} rostros guardados")
    print(f"Índice CSV: {metadata_path}")
    print(f"Muestra visual: {sheet_path}")


if __name__ == "__main__":
    main()
