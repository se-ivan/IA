"""Prepara ejemplos negativos diversos para la clase 'desconocido' (rechazo open-set).

Combina:
  1. Rostros de personas distintas del dataset académico LFW (recortados con el mismo
     Haar Cascade + square_crop 96x96 que el resto del proyecto), agrupados en lotes
     disjuntos de identidades para evitar fuga de personas entre train/val/test.
  2. Rostros extraídos de videos modernos locales colocados en data/videos/desconocido/
     (limitados por video para mantener alta diversidad de identidades).

Agrega los registros a data/faces/metadata.csv y actualiza reports/dataset_samples.png.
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
from extract_faces import (
    LABELS_PATH,
    ROOT,
    VIDEO_EXTENSIONS,
    blur_score,
    has_valid_eyes,
    load_eye_detector,
    load_haar_detector,
    save_contact_sheet,
    square_crop,
)


def extract_lfw_unknowns(
    lfw_root: Path,
    output_root: Path,
    detector: cv2.CascadeClassifier,
    target_people: int = 700,
    num_groups: int = 7,
    seed: int = 42,
) -> list[dict[str, object]]:
    people_dirs = sorted(p for p in lfw_root.iterdir() if p.is_dir())
    if not people_dirs:
        raise FileNotFoundError(f"No se encontraron carpetas de LFW en {lfw_root}")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(people_dirs))
    records: list[dict[str, object]] = []
    saved = 0

    for idx in order:
        if saved >= target_people:
            break
        pdir = people_dirs[int(idx)]
        imgs = sorted(pdir.glob("*.jpg"))
        if not imgs:
            continue
        bgr = cv2.imread(str(imgs[0]))
        if bgr is None:
            continue
        gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
        if not len(faces):
            continue
        face = max(faces, key=lambda b: int(b[2]) * int(b[3]))
        crop = square_crop(bgr, face, output_size=IMAGE_SIZE)
        if crop is None:
            continue
        sharpness = blur_score(crop)
        if sharpness < 25.0:
            continue

        group_idx = (saved % num_groups) + 1
        video_id = f"desconocido__lfw_group_{group_idx:02d}"
        out_dir = output_root / "desconocido" / video_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"lfw_{saved:05d}_{pdir.name[:24]}.jpg"
        if cv2.imwrite(str(out_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
            x, y, w, h = [int(v) for v in face]
            records.append({
                "path": out_path.resolve().relative_to(ROOT).as_posix(),
                "label": "desconocido",
                "video_id": video_id,
                "source_video": f"desconocido/lfw_group_{group_idx:02d}",
                "frame_index": saved,
                "timestamp_sec": 0.0,
                "x": x, "y": y, "width": w, "height": h,
                "sharpness": round(sharpness, 2),
            })
            saved += 1

    print(f"LFW extraídos para 'desconocido': {saved} personas distintas en {num_groups} grupos disjuntos")
    return records


def extract_video_unknowns(
    videos_dir: Path,
    output_root: Path,
    detector: cv2.CascadeClassifier,
    eye_detector: cv2.CascadeClassifier,
    sample_seconds: float = 0.5,
    max_faces_per_video: int = 45,
) -> list[dict[str, object]]:
    if not videos_dir.exists():
        return []
    videos = sorted(
        p for p in videos_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    records: list[dict[str, object]] = []
    for video in videos:
        rel = video.relative_to(videos_dir.parent).as_posix()
        video_id = f"desconocido__vid_{hashlib.sha1(rel.encode('utf-8')).hexdigest()[:10]}"
        out_dir = output_root / "desconocido" / video_id
        out_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            continue
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        step = max(1, round(fps * sample_seconds))
        frame_idx = 0
        saved = 0
        while True:
            if frame_idx % step != 0:
                if not cap.grab():
                    break
                frame_idx += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=7, minSize=(72, 72))
            if len(faces):
                face = max(faces, key=lambda b: int(b[2]) * int(b[3]))
                if has_valid_eyes(gray, face, eye_detector):
                    crop = square_crop(frame, face, output_size=IMAGE_SIZE)
                    if crop is not None:
                        sharpness = blur_score(crop)
                        if sharpness >= 35.0:
                            out_path = out_dir / f"frame_{frame_idx:08d}.jpg"
                            if cv2.imwrite(str(out_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                                x, y, w, h = [int(v) for v in face]
                                records.append({
                                    "path": out_path.resolve().relative_to(ROOT).as_posix(),
                                    "label": "desconocido",
                                    "video_id": video_id,
                                    "source_video": rel,
                                    "frame_index": frame_idx,
                                    "timestamp_sec": round(frame_idx / fps, 3),
                                    "x": x, "y": y, "width": w, "height": h,
                                    "sharpness": round(sharpness, 2),
                                })
                                saved += 1
                                if saved >= max_faces_per_video:
                                    break
            frame_idx += 1
        cap.release()
        print(f"  {video.name}: {saved} rostros modernos extraídos para 'desconocido'")
    return records


def extract_background_negatives(
    videos_root: Path,
    output_root: Path,
    detector: cv2.CascadeClassifier,
    target_crops: int = 160,
    num_groups: int = 4,
    seed: int = 123,
) -> list[dict[str, object]]:
    """Extrae recortes de fondo SIN rostro para que falsas detecciones de Haar caigan en 'desconocido'."""
    videos = sorted(
        p for p in videos_root.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        return []
    rng = np.random.default_rng(seed)
    records: list[dict[str, object]] = []
    saved = 0
    per_video = max(4, target_crops // max(1, len(videos)) + 1)

    for video in videos:
        if saved >= target_crops:
            break
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            continue
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 300
        frame_indices = np.linspace(15, max(20, total - 15), num=per_video, dtype=int)
        for fi in frame_indices:
            if saved >= target_crops:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            if h < 140 or w < 140:
                continue
            gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            faces = detector.detectMultiScale(gray, 1.1, 4, minSize=(36, 36))
            for _ in range(5):
                side = int(rng.integers(72, min(200, min(h, w) - 10)))
                x = int(rng.integers(0, w - side))
                y = int(rng.integers(0, h - side))
                # Evitar traslape con cualquier rostro real
                overlaps = False
                for fx, fy, fw, fh in faces:
                    if not (x + side < fx or x > fx + fw or y + side < fy or y > fy + fh):
                        overlaps = True
                        break
                if overlaps:
                    continue
                crop = cv2.resize(frame[y:y + side, x:x + side], IMAGE_SIZE, interpolation=cv2.INTER_AREA)
                group_idx = (saved % num_groups) + 1
                video_id = f"desconocido__bg_group_{group_idx:02d}"
                out_dir = output_root / "desconocido" / video_id
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / f"bg_{saved:05d}.jpg"
                if cv2.imwrite(str(out_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
                    records.append({
                        "path": out_path.resolve().relative_to(ROOT).as_posix(),
                        "label": "desconocido",
                        "video_id": video_id,
                        "source_video": f"desconocido/bg_group_{group_idx:02d}",
                        "frame_index": int(fi),
                        "timestamp_sec": 0.0,
                        "x": x, "y": y, "width": side, "height": side,
                        "sharpness": round(blur_score(crop), 2),
                    })
                    saved += 1
                    break
        cap.release()
    print(f"Fondos sin rostro extraídos para 'desconocido': {saved} recortes en {num_groups} grupos")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lfw-dir", type=Path, default=Path.home() / "scikit_learn_data" / "lfw_home" / "lfw_funneled")
    parser.add_argument("--videos-dir", type=Path, default=ROOT / "data" / "videos" / "desconocido")
    parser.add_argument("--faces-dir", type=Path, default=ROOT / "data" / "faces")
    parser.add_argument("--lfw-count", type=int, default=700)
    parser.add_argument("--bg-count", type=int, default=160)
    parser.add_argument("--max-faces-per-video", type=int, default=45)
    args = parser.parse_args()

    metadata_path = args.faces_dir / "metadata.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Primero ejecuta extract_faces.py para generar {metadata_path}")

    # Conservar las filas de las personas conocidas y regenerar 'desconocido'
    with metadata_path.open("r", encoding="utf-8", newline="") as f:
        existing = [row for row in csv.DictReader(f) if row["label"] != "desconocido"]

    unknown_dir = args.faces_dir / "desconocido"
    if unknown_dir.exists():
        shutil.rmtree(unknown_dir)

    detector = load_haar_detector()
    eye_detector = load_eye_detector()

    new_records: list[dict[str, object]] = []
    new_records.extend(extract_lfw_unknowns(args.lfw_dir, args.faces_dir, detector, target_people=args.lfw_count))
    new_records.extend(
        extract_video_unknowns(
            args.videos_dir, args.faces_dir, detector, eye_detector,
            max_faces_per_video=args.max_faces_per_video,
        )
    )
    new_records.extend(
        extract_background_negatives(
            args.videos_dir, args.faces_dir, detector, target_crops=args.bg_count
        )
    )

    all_records = existing + new_records
    fieldnames = [
        "path", "label", "video_id", "source_video", "frame_index",
        "timestamp_sec", "x", "y", "width", "height", "sharpness",
    ]
    with metadata_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_records)

    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    save_contact_sheet(all_records, labels, ROOT / "reports" / "dataset_samples.png")
    print(f"\nTotal en metadata.csv: {len(all_records)} rostros ({len(new_records)} de 'desconocido')")


if __name__ == "__main__":
    main()
