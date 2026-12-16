"""Mide qué tan consistente es la CNN ante cambios de imagen en los videos de TEST.

Usa reports/split_manifest.json (los mismos videos nunca vistos) y aplica a cada
recorte una perturbación fija: blanco y negro, oscuro, sobreexpuesto, bajo contraste,
luz cálida, desenfoque, baja resolución, JPEG fuerte, ruido y encuadre desplazado.
Reporta exactitud por fotograma y por video para cada condición.

Uso:
  python src/evaluar_robustez.py                         # modelo de models/
  python src/evaluar_robustez.py --model otra/ruta.keras --out reports/robustez.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

from cnn_model import IMAGE_SIZE

ROOT = Path(__file__).resolve().parents[1]


def _gris(im):
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    return np.repeat(g[..., None], 3, axis=2)


def _gamma(im, g):
    return (255.0 * (im / 255.0) ** g)


def _jpeg(im, q):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def _baja(im, side):
    small = cv2.resize(im, (side, side), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)


def _desplazar(im):
    h, w = im.shape[:2]
    m = np.float32([[1.12, 0, -0.06 * w - 6], [0, 1.12, -0.06 * h + 5]])
    return cv2.warpAffine(im, m, (w, h), borderMode=cv2.BORDER_REFLECT)


def _sombra_lateral(im):
    """Mitad del rostro en sombra (luz lateral de ventana o lámpara)."""
    w = im.shape[1]
    grad = np.linspace(1.0, 0.35, w, dtype=np.float32)[None, :, None]
    return im * grad


RNG = np.random.default_rng(0)
CONDICIONES = {
    "original": lambda im: im,
    "blanco_y_negro": _gris,
    "oscuro (gamma 2.2)": lambda im: _gamma(im, 2.2),
    "sobreexpuesto (gamma 0.45)": lambda im: _gamma(im, 0.45),
    "bajo_contraste": lambda im: 0.5 * im + 64,
    "luz_calida": lambda im: im * np.array([1.15, 1.0, 0.8]),
    "luz_fria": lambda im: im * np.array([0.82, 1.0, 1.18]),
    "sombra_lateral": _sombra_lateral,
    "desenfoque": lambda im: cv2.GaussianBlur(im, (0, 0), 1.6),
    "baja_resolucion (32px)": lambda im: _baja(im, 32),
    "jpeg_calidad_20": lambda im: _jpeg(im, 20),
    "ruido": lambda im: im + RNG.normal(0, 8, im.shape),
    "encuadre_desplazado": _desplazar,
    "byn + oscuro": lambda im: _gamma(_gris(im), 2.0),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "face_classifier.keras")
    ap.add_argument("--labels", type=Path, default=ROOT / "models" / "class_names.json")
    ap.add_argument("--metadata", type=Path, default=ROOT / "data" / "faces" / "metadata.csv")
    ap.add_argument("--manifest", type=Path, default=ROOT / "reports" / "split_manifest.json")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "robustez.json")
    ap.add_argument("--no-tta", action="store_true")
    args = ap.parse_args()

    model = tf.keras.models.load_model(args.model, compile=False)
    classes = json.loads(args.labels.read_text(encoding="utf-8"))["classes"]
    test_ids = set(json.loads(args.manifest.read_text(encoding="utf-8"))["splits"]["test"])
    data = pd.read_csv(args.metadata)
    test = data[data.video_id.isin(test_ids)].reset_index(drop=True)
    y = np.array([classes.index(c) for c in test.label])
    base = np.stack([
        cv2.resize(cv2.cvtColor(cv2.imread(str(ROOT / p)), cv2.COLOR_BGR2RGB), IMAGE_SIZE, interpolation=cv2.INTER_AREA)
        for p in test.path
    ]).astype(np.float32)

    results = {}
    print(f"Test: {len(test)} rostros de {test.video_id.nunique()} videos")
    print(f"{'condición':30s} {'frame':>7s} {'video':>7s}")
    for name, fn in CONDICIONES.items():
        x = np.clip(np.stack([fn(im) for im in base]), 0, 255).astype(np.float32)
        probs = model.predict(x, batch_size=64, verbose=0)
        if not args.no_tta:
            probs = (probs + model.predict(x[:, :, ::-1], batch_size=64, verbose=0)) / 2
        pred = probs.argmax(1)
        frame_acc = float((pred == y).mean())
        ok = []
        for _, g in test.groupby("video_id"):
            idx = g.index.to_numpy()
            ok.append(int(probs[idx].mean(0).argmax() == y[idx[0]]))
        video_acc = float(np.mean(ok))
        por_clase = {c: round(float((pred[y == i] == i).mean()), 4) for i, c in enumerate(classes) if (y == i).any()}
        results[name] = {"frame_accuracy": round(frame_acc, 4), "video_accuracy": round(video_acc, 4), "por_clase": por_clase}
        print(f"{name:30s} {frame_acc*100:6.1f}% {video_acc*100:6.1f}%")
    print("\nAcierto por persona (recall por fotograma):")
    print(f"{'condición':30s} " + " ".join(f"{c[:10]:>10s}" for c in classes))
    for name, r in results.items():
        print(f"{name:30s} " + " ".join(f"{r['por_clase'].get(c, float('nan'))*100:9.1f}%" for c in classes))
    vals = [r["frame_accuracy"] for r in results.values()]
    results["_resumen"] = {"promedio_frame": round(float(np.mean(vals)), 4), "peor_frame": round(float(np.min(vals)), 4)}
    print(f"Promedio: {np.mean(vals)*100:.1f}% | Peor caso: {np.min(vals)*100:.1f}%")
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
