"""Calibra el umbral de confianza de la cámara con el conjunto de VALIDACIÓN.

Con mixup y label smoothing la red da probabilidades "suaves", así que un 72% fijo
rechaza rostros bien clasificados (sobre todo con otra cámara). Este script busca el
umbral más bajo que todavía rechaza al >= 99.5% de los rostros 'desconocido' de validación
(aplicando las mismas compuertas que src/camara.py) y lo guarda en models/class_names.json.

Uso (train_cnn.py ya lo ejecuta al final):
  python src/calibrar_umbral.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
MARGEN_MIN = 0.22


def calibrar(model_path: Path, labels_path: Path, metadata: Path, manifest: Path,
             rechazo_objetivo: float = 0.995, piso: float = 0.45, techo: float = 0.72) -> dict:
    modelo = tf.keras.models.load_model(model_path, compile=False)
    inf = tf.keras.Model(modelo.input, [modelo.get_layer("global_avg_pool").output,
                                        modelo.get_layer("dense_lrelu").output, modelo.output])
    cfg = json.loads(labels_path.read_text(encoding="utf-8"))
    cls = cfg["classes"]
    val_ids = set(json.loads(manifest.read_text(encoding="utf-8"))["splits"]["val"])
    d = pd.read_csv(metadata)
    d = d[d.video_id.isin(val_ids)].reset_index(drop=True)
    x = np.stack([cv2.cvtColor(cv2.imread(str(ROOT / p)), cv2.COLOR_BGR2RGB) for p in d.path]).astype(np.float32)
    n = len(x)
    out = inf.predict(np.concatenate([x, x[:, :, ::-1]]), verbose=0)
    g, de, p = [(o[:n] + o[n:]) / 2 for o in out]
    g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-8
    de /= np.linalg.norm(de, axis=1, keepdims=True) + 1e-8
    pred = p.argmax(1)
    top = np.sort(p, 1)
    margen = top[:, -1] - top[:, -2]
    zeros_g, zeros_d = np.zeros(g.shape[1]), np.zeros(de.shape[1])
    sim_g = np.array([g[i] @ np.asarray(cfg["gap_centroids"].get(cls[k], zeros_g)) for i, k in enumerate(pred)])
    sim_d = np.array([de[i] @ np.asarray(cfg["dense_centroids"].get(cls[k], zeros_d)) for i, k in enumerate(pred)])
    es_conocida = np.array([cls[k] != "desconocido" for k in pred])
    base = (es_conocida & (margen >= MARGEN_MIN)
            & (sim_g >= cfg["minimum_gap_similarity"]) & (sim_d >= cfg["minimum_dense_similarity"]))
    y = np.array([cls.index(c) for c in d.label])
    desconocido = d.label.to_numpy() == "desconocido"

    elegido, filas = techo, []
    for umbral in np.round(np.arange(techo, piso - 1e-9, -0.02), 2):
        acepta = base & (p.max(1) >= umbral)
        rechazo = float((~acepta)[desconocido].mean())
        aciertos = float((acepta & (pred == y))[~desconocido].mean())
        filas.append((float(umbral), aciertos, rechazo))
        if rechazo >= rechazo_objetivo:
            elegido = float(umbral)
    cfg["minimum_confidence"] = elegido
    cfg["minimum_margin"] = MARGEN_MIN
    labels_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== Calibración del umbral (validación, {n} rostros) ===")
    for umbral, aciertos, rechazo in filas:
        marca = "  <- elegido" if umbral == elegido else ""
        print(f"  conf >= {umbral:.2f}: conocidos aceptados {aciertos * 100:5.1f}% | desconocidos rechazados {rechazo * 100:5.1f}%{marca}")
    return {"minimum_confidence": elegido}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rechazo", type=float, default=0.995, help="Rechazo mínimo de desconocidos en validación")
    args = ap.parse_args()
    calibrar(ROOT / "models" / "face_classifier.keras", ROOT / "models" / "class_names.json",
             ROOT / "data" / "faces" / "metadata.csv", ROOT / "reports" / "split_manifest.json", args.rechazo)


if __name__ == "__main__":
    main()
