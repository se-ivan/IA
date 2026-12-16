"""Evalúa un modelo guardado en val y test (split oficial por video), con y sin TTA.

Uso:  .venv311/bin/python src/evaluar.py [models/cnn_mejorada.keras]
Guarda reports/tables/resultados_<nombre>.json y la matriz de confusión de test en CSV.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["earthquake", "flood", "tornado", "wildfire"]
modelo = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models" / "cnn_mejorada.keras"
data = Path(os.environ.get("DISASTER_CACHE", ROOT / "cache"))
rep = Path(os.environ.get("DISASTER_REPORTS", ROOT / "reports" / "tables")); rep.mkdir(parents=True, exist_ok=True)
m = tf.keras.models.load_model(modelo)
H, W = m.input_shape[1:3]

def predecir(X, tta):
    ps = []
    for i in range(0, len(X), 256):
        b = X[i:i + 256]
        vistas = [b, b[:, :, ::-1], b[:, 11:133, 19:237]] if tta else [b]
        ps.append(np.mean([m(tf.image.resize(tf.cast(v, tf.float32), (H, W)), training=False).numpy() for v in vistas], axis=0))
    return np.concatenate(ps)

salida = {"modelo": modelo.name}
for split in ("val", "test"):
    d = np.load(data / f"{split}.npz"); X, y, v = d["X"], d["y"], d["vid"]
    for tta in (False, True):
        p = predecir(X, tta); pred = p.argmax(1)
        vids = np.unique(v)
        vy = np.array([y[v == x][0] for x in vids]); vp = np.array([p[v == x].mean(0).argmax() for x in vids])
        r = {"accuracy": float((pred == y).mean()), "macro_f1": float(f1_score(y, pred, average="macro")),
             "balanced_accuracy": float(balanced_accuracy_score(y, pred)), "n_imagenes": int(len(y)),
             "video_accuracy": float((vy == vp).mean()), "video_macro_f1": float(f1_score(vy, vp, average="macro")),
             "n_videos": int(len(vids)),
             "report": classification_report(y, pred, target_names=CLASSES, output_dict=True, zero_division=0),
             "confusion_matrix": confusion_matrix(y, pred, labels=range(4)).tolist(),
             "video_confusion_matrix": confusion_matrix(vy, vp, labels=range(4)).tolist()}
        clave = f"{split}_{'tta' if tta else 'simple'}"
        salida[clave] = r
        print(f"{clave:12s} imagen: acc={r['accuracy']:.3f} macroF1={r['macro_f1']:.3f} | video: acc={r['video_accuracy']:.3f} ({r['n_videos']} videos)")
        if split == "test" and tta:
            with (rep / f"confusion_test_{modelo.stem}.csv").open("w") as f:
                f.write("real/predicho," + ",".join(CLASSES) + "\n")
                for n, row in zip(CLASSES, r["confusion_matrix"]):
                    f.write(n + "," + ",".join(map(str, row)) + "\n")
(rep / f"resultados_{modelo.stem}.json").write_text(json.dumps(salida, ensure_ascii=False, indent=2) + "\n")
