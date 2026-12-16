"""Agrega (o reemplaza) una persona nueva a partir de uno o varios videos suyos.

Pensado para cuando solo hay 1-2 videos de la persona: cada video se divide en
N segmentos de tiempo y cada segmento cuenta como un "video" distinto, así
train/val/test reciben partes diferentes de la grabación (con un hueco de
--hueco segundos entre segmentos para que no haya fotogramas casi idénticos
en dos conjuntos).

Ejemplo:
  python src/agregar_persona.py --clase ivan --nombre "Iván" --segmentos 8 --cada 2
  (los videos van en data/videos/ivan/)
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2

from cnn_model import IMAGE_SIZE
from extract_faces import (
    LABELS_PATH, ROOT, VIDEO_EXTENSIONS, blur_score, has_valid_eyes,
    load_eye_detector, load_haar_detector, square_crop,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clase", required=True, help="Nombre de carpeta / clase, ej. ivan")
    ap.add_argument("--nombre", required=True, help="Nombre visible, ej. Iván")
    ap.add_argument("--videos", type=Path, default=None, help="Carpeta de videos (por defecto data/videos/<clase>)")
    ap.add_argument("--segmentos", type=int, default=8, help="Segmentos por video (mínimo 3 en total)")
    ap.add_argument("--hueco", type=float, default=1.0, help="Segundos descartados entre segmentos")
    ap.add_argument("--cada", type=int, default=2, help="Analizar 1 de cada N fotogramas")
    ap.add_argument("--min-face-size", type=int, default=72)
    ap.add_argument("--min-neighbors", type=int, default=6)
    ap.add_argument("--min-blur", type=float, default=35.0)
    ap.add_argument("--revisar-ojos", action="store_true", help="Exigir ojos detectados (con lentes descarta muchos rostros)")
    args = ap.parse_args()

    videos_dir = args.videos or ROOT / "data" / "videos" / args.clase
    faces_root = ROOT / "data" / "faces"
    videos = sorted(p for p in videos_dir.rglob("*") if p.suffix.lower() in VIDEO_EXTENSIONS)
    if not videos:
        raise FileNotFoundError(f"No hay videos en {videos_dir}")
    if len(videos) * args.segmentos < 3:
        ap.error("Se necesitan al menos 3 segmentos en total para train/val/test")

    # 1) Registrar la clase en labels.json (antes de 'desconocido')
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    labels.pop(args.clase, None)
    reject = {k: v for k, v in labels.items() if k == "desconocido"}
    labels = {k: v for k, v in labels.items() if k != "desconocido"}
    labels[args.clase] = args.nombre
    labels.update(reject)
    LABELS_PATH.write_text(json.dumps(labels, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 2) Extraer rostros por segmento
    out_class = faces_root / args.clase
    if out_class.exists():
        shutil.rmtree(out_class)
    detector = load_haar_detector()
    eye_det = load_eye_detector() if args.revisar_ojos else None
    records: list[dict[str, object]] = []
    for vi, video in enumerate(videos, start=1):
        cap = cv2.VideoCapture(str(video))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        seg_len = total / args.segmentos
        gap = int(args.hueco * fps / 2)
        rel = video.relative_to(ROOT / "data" / "videos").as_posix() if video.is_relative_to(ROOT / "data" / "videos") else video.name
        idx = 0
        per_seg = [0] * args.segmentos
        while True:
            ok = cap.grab()
            if not ok:
                break
            seg = min(args.segmentos - 1, int(idx / seg_len))
            start, end = seg * seg_len, (seg + 1) * seg_len
            usable = (idx >= start + gap or seg == 0) and (idx < end - gap or seg == args.segmentos - 1)
            if idx % args.cada == 0 and usable:
                _, frame = cap.retrieve()
                gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                faces = detector.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=args.min_neighbors,
                    minSize=(args.min_face_size, args.min_face_size),
                )
                if len(faces):
                    face = max(faces, key=lambda b: int(b[2]) * int(b[3]))
                    if eye_det is None or has_valid_eyes(gray, face, eye_det):
                        crop = square_crop(frame, face, output_size=IMAGE_SIZE)
                        if crop is not None and blur_score(crop) >= args.min_blur:
                            video_id = f"{args.clase}__v{vi:02d}_seg{seg + 1:02d}"
                            out_dir = out_class / video_id
                            out_dir.mkdir(parents=True, exist_ok=True)
                            out_path = out_dir / f"frame_{idx:08d}.jpg"
                            cv2.imwrite(str(out_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                            x, y, w, h = [int(v) for v in face]
                            records.append({
                                "path": out_path.relative_to(ROOT).as_posix(), "label": args.clase,
                                "video_id": video_id, "source_video": f"{rel}#seg{seg + 1:02d}",
                                "frame_index": idx, "timestamp_sec": round(idx / fps, 3),
                                "x": x, "y": y, "width": w, "height": h,
                                "sharpness": round(blur_score(crop), 2),
                            })
                            per_seg[seg] += 1
            idx += 1
        cap.release()
        print(f"{video.name}: {sum(per_seg)} rostros | por segmento: {per_seg}")

    # 3) Actualizar metadata.csv (reemplaza filas previas de esta clase)
    meta = faces_root / "metadata.csv"
    rows = []
    fields = list(records[0].keys())
    if meta.is_file():
        with meta.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or fields
            rows = [r for r in reader if r["label"] != args.clase]
    rows.extend(records)
    with meta.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Clase '{args.clase}' ({args.nombre}): {len(records)} rostros. Total en metadata: {len(rows)}")


if __name__ == "__main__":
    main()
