"""Entrena desde cero una CNN para clasificar recortes faciales por persona.

Aplica el flujo de Apuntes de Inteligencia Artificial y CNN.ipynb:
  - División estricta por video de origen (evita fuga de datos entre fotogramas)
  - Ponderación equilibrada por clase y por video
  - Entrenamiento con CategoricalCrossentropy + Adam + ReduceLROnPlateau + EarlyStopping
  - Evaluación en videos de prueba no vistos (por fotograma y por voto mayoritario de video)
  - Generación de curvas train/val, matriz de confusión y cuadrículas de aciertos/errores
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from aumentos import a_gris, aumentar
from calibrar_umbral import calibrar
from cnn_model import IMAGE_SIZE, build_face_cnn

ROOT = Path(__file__).resolve().parents[1]
LABELS_PATH = Path(__file__).with_name("labels.json")
SEED = 42


def split_by_video(
    data: pd.DataFrame,
    class_names: list[str],
    seed: int,
    test_ratio: float = 0.25,
    val_ratio: float = 0.15,
) -> dict[str, list[str]]:
    """Asigna videos completos a train/val/test, garantizando cada clase en todos los splits."""
    rng = np.random.default_rng(seed)
    result = {"train": [], "val": [], "test": []}
    for label in class_names:
        sub = data.loc[data.label == label]
        counts = sub.groupby("video_id").size()
        video_ids = np.array(sorted(counts.index.tolist()))
        if len(video_ids) < 3:
            raise ValueError(
                f"La clase '{label}' tiene {len(video_ids)} video(s) con rostros; "
                "se necesitan al menos 3 videos distintos para train/val/test."
            )
        # Preferir videos con suficientes fotogramas para val y test; dejar clips muy cortos en train
        rich_ids = np.array(sorted(counts[counts >= 25].index.tolist()))
        short_ids = np.array(sorted(counts[counts < 25].index.tolist()))
        if len(rich_ids) >= 3:
            rng.shuffle(rich_ids)
            pool = np.concatenate([rich_ids, short_ids])
        else:
            rng.shuffle(video_ids)
            pool = video_ids
        n_test = max(1, int(round(len(video_ids) * test_ratio)))
        n_val = max(1, int(round(len(video_ids) * val_ratio)))
        while n_test + n_val >= len(video_ids):
            if n_test >= n_val and n_test > 1:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1
            else:
                break
        result["test"].extend(pool[:n_test].tolist())
        result["val"].extend(pool[n_test:n_test + n_val].tolist())
        result["train"].extend(pool[n_test + n_val:].tolist())
    return result


def make_dataset(
    frame: pd.DataFrame,
    class_to_index: dict[str, int],
    training: bool,
    batch_size: int,
    weights: np.ndarray | None = None,
    p_gray: float = 0.30,
    force_gray: bool = False,
    mixup: float = 0.0,
) -> tf.data.Dataset:
    paths = [str((ROOT / path).resolve()) for path in frame.path]
    labels = np.asarray([class_to_index[label] for label in frame.label], dtype=np.int32)
    if weights is not None:
        ds = tf.data.Dataset.from_tensor_slices((paths, labels, weights))
    else:
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    num_classes = len(class_to_index)

    def load_image(path, label, weight=None):
        contents = tf.io.read_file(path)
        image = tf.io.decode_jpeg(contents, channels=3)
        image = tf.image.resize(image, IMAGE_SIZE, antialias=True)
        image = tf.cast(image, tf.float32)
        if training:
            # Aumento fuerte: color, gris, gamma, encuadre, desenfoque, baja resolución, JPEG, oclusión
            image = aumentar(image, IMAGE_SIZE, p_gray=p_gray)
        elif force_gray:
            image = a_gris(image)
        target = tf.one_hot(label, depth=num_classes)
        return (image, target, weight) if weight is not None else (image, target)

    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.shuffle(len(frame), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    if training and mixup > 0:
        ds = ds.map(lambda *b: _mixup_batch(b, mixup), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def _mixup_batch(batch, alpha: float):
    """Mixup entre ejemplos del mismo lote: suaviza fronteras y reduce el sobreajuste."""
    images, targets = batch[0], batch[1]
    n = tf.shape(images)[0]
    g1 = tf.random.gamma((n,), alpha)
    g2 = tf.random.gamma((n,), alpha)
    lam = g1 / (g1 + g2)
    lam = tf.maximum(lam, 1.0 - lam)  # la imagen original domina
    perm = tf.random.shuffle(tf.range(n))
    li = tf.reshape(lam, (-1, 1, 1, 1))
    lt = tf.reshape(lam, (-1, 1))
    images = li * images + (1.0 - li) * tf.gather(images, perm)
    targets = lt * targets + (1.0 - lt) * tf.gather(targets, perm)
    if len(batch) == 3:
        return images, targets, batch[2]
    return images, targets


def predict_tta(model: tf.keras.Model, ds: tf.data.Dataset) -> np.ndarray:
    """Promedia la predicción del rostro original y su espejo (test-time augmentation)."""
    p1 = model.predict(ds.map(lambda x, *_: x), verbose=0)
    p2 = model.predict(ds.map(lambda x, *_: tf.image.flip_left_right(x)), verbose=0)
    return (p1 + p2) / 2.0


def sample_weights(frame: pd.DataFrame, class_names: list[str]) -> np.ndarray:
    """Equilibra el peso entre clases y entre videos para que clips largos no dominen."""
    weights = np.zeros(len(frame), dtype=np.float32)
    for label in class_names:
        class_rows = np.flatnonzero(frame.label.to_numpy() == label)
        class_videos = frame.iloc[class_rows].video_id.nunique()
        for _, row_indices in frame.iloc[class_rows].groupby("video_id").groups.items():
            positions = frame.index.get_indexer(row_indices)
            weights[positions] = 1.0 / (class_videos * len(positions))
    weights *= len(weights) / weights.sum()
    return weights


def plot_training_curves(history: dict[str, list[float]], output_path: Path) -> None:
    epochs = range(1, len(history["accuracy"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax1.plot(epochs, history["accuracy"], "o-", label="Entrenamiento", linewidth=2, markersize=4)
    ax1.plot(epochs, history["val_accuracy"], "s-", label="Validación", linewidth=2, markersize=4)
    ax1.set_title("Exactitud (Accuracy) — Train vs Validación", fontweight="bold")
    ax1.set_xlabel("Época")
    ax1.set_ylabel("Accuracy")
    ax1.set_ylim(0, 1.05)
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, history["loss"], "o-", label="Entrenamiento", linewidth=2, markersize=4)
    ax2.plot(epochs, history["val_loss"], "s-", label="Validación", linewidth=2, markersize=4)
    ax2.set_title("Pérdida (Loss) — Train vs Validación", fontweight="bold")
    ax2.set_xlabel("Época")
    ax2.set_ylabel("Categorical Crossentropy")
    ax2.grid(alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    display_names: list[str],
    output_path: Path,
) -> None:
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Proporción por clase real")

    ticks = np.arange(len(display_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(display_names, rotation=20, ha="right")
    ax.set_yticklabels(display_names)
    ax.set_xlabel("Clase predicha", fontweight="bold")
    ax.set_ylabel("Clase real", fontweight="bold")
    ax.set_title("Matriz de confusión (conjunto de prueba — videos no vistos)", fontweight="bold")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(
                j, i,
                f"{cm[i, j]}\n({cm_norm[i, j] * 100:.1f}%)",
                ha="center", va="center", color=color, fontsize=9, fontweight="bold",
            )

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_prediction_grid(
    test_frame: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
    labels_map: dict[str, str],
    indices: np.ndarray,
    title: str,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(8.5, 8.5))
    axes_flat = axes.ravel()

    if len(indices) == 0:
        for ax in axes_flat:
            ax.axis("off")
        fig.suptitle(f"{title} (0 casos)", fontsize=12, fontweight="bold")
        plt.tight_layout()
        fig.savefig(output_path, dpi=140)
        plt.close(fig)
        return

    rng = np.random.default_rng(SEED)
    chosen = rng.choice(indices, size=min(9, len(indices)), replace=False) if len(indices) > 9 else indices

    for idx_pos, ax in enumerate(axes_flat):
        ax.axis("off")
        if idx_pos < len(chosen):
            row_idx = int(chosen[idx_pos])
            img_path = ROOT / str(test_frame.iloc[row_idx]["path"])
            bgr = cv2.imread(str(img_path))
            if bgr is not None:
                ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            pred_name = labels_map[class_names[int(y_pred[row_idx])]]
            true_name = labels_map[class_names[int(y_true[row_idx])]]
            conf = float(probabilities[row_idx, int(y_pred[row_idx])])
            is_ok = int(y_pred[row_idx]) == int(y_true[row_idx])
            color = "#1b7a2f" if is_ok else "#b81d24"
            ax.set_title(
                f"Pred: {pred_name} ({conf * 100:.0f}%)\nReal: {true_name}",
                fontsize=8.5,
                color=color,
                fontweight="bold",
            )

    fig.suptitle(f"{title} (total: {len(indices)})", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_by_video(
    test_frame: pd.DataFrame,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
    labels_map: dict[str, str],
) -> dict[str, object]:
    """Evalúa la predicción agregada por video (promedio de probabilidades)."""
    video_results = []
    correct_videos = 0
    for video_id, group in test_frame.groupby("video_id", sort=True):
        idxs = group.index.to_numpy()
        mean_probs = probabilities[idxs].mean(axis=0)
        pred_idx = int(np.argmax(mean_probs))
        true_idx = int(y_true[idxs[0]])
        is_correct = pred_idx == true_idx
        correct_videos += int(is_correct)
        video_results.append({
            "video_id": str(video_id),
            "source_video": str(group.iloc[0]["source_video"]),
            "frames": int(len(idxs)),
            "true_class": labels_map[class_names[true_idx]],
            "predicted_class": labels_map[class_names[pred_idx]],
            "mean_confidence": round(float(mean_probs[pred_idx]), 4),
            "correct": bool(is_correct),
        })
    return {
        "video_accuracy": float(correct_videos / max(1, len(video_results))),
        "correct_videos": int(correct_videos),
        "total_videos": int(len(video_results)),
        "videos": video_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=ROOT / "data" / "faces" / "metadata.csv")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--test-ratio", type=float, default=0.25)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--min-confidence", type=float, default=0.60)
    parser.add_argument("--split-manifest", type=Path, default=None,
                        help="Reutiliza la división train/val/test de un split_manifest.json previo (comparación justa)")
    parser.add_argument("--p-gray", type=float, default=0.30, help="Probabilidad de convertir a blanco y negro al entrenar")
    parser.add_argument("--mixup", type=float, default=0.2, help="Alpha de mixup (0 lo desactiva)")
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs y batch-size deben ser mayores que cero")

    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    class_names = list(labels.keys())
    class_to_index = {name: index for index, name in enumerate(class_names)}
    metadata_path = args.metadata if args.metadata.is_absolute() else ROOT / args.metadata
    if not metadata_path.exists():
        raise FileNotFoundError(f"No existe {metadata_path}. Primero ejecuta src/extract_faces.py")

    data = pd.read_csv(metadata_path).dropna(subset=["path", "label", "video_id"]).reset_index(drop=True)
    if data.empty:
        raise ValueError("El índice de rostros está vacío; revisa la extracción de videos.")
    data = data[data.label.isin(class_names)].reset_index(drop=True)
    missing_files = [p for p in data.path if not (ROOT / p).is_file()]
    if missing_files:
        raise FileNotFoundError(f"Faltan {len(missing_files)} imágenes. Ejemplo: {missing_files[0]}")

    tf.keras.utils.set_random_seed(args.seed)
    if args.split_manifest is not None:
        split = json.loads(args.split_manifest.read_text(encoding="utf-8"))["splits"]
    else:
        split = split_by_video(data, class_names, args.seed, args.test_ratio, args.val_ratio)
    manifest = {
        "seed": args.seed,
        "method": "por video de origen, estratificado por clase (sin fuga de fotogramas)",
        "image_size": list(IMAGE_SIZE),
        "splits": {name: sorted(video_ids) for name, video_ids in split.items()},
        "counts": {},
    }
    frames: dict[str, pd.DataFrame] = {}
    for split_name, video_ids in split.items():
        frame = data[data.video_id.isin(video_ids)].copy().reset_index(drop=True)
        frames[split_name] = frame
        manifest["counts"][split_name] = {
            "images": int(len(frame)),
            "videos": int(frame.video_id.nunique()),
            "classes": {name: int((frame.label == name).sum()) for name in class_names},
        }

    model_dir = ROOT / "models"
    report_dir = ROOT / "reports"
    model_dir.mkdir(exist_ok=True)
    report_dir.mkdir(exist_ok=True)
    (report_dir / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== Distribución de datos (por video) ===")
    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))

    model = build_face_cnn(num_classes=len(class_names), image_size=IMAGE_SIZE)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=args.label_smoothing),
        metrics=["accuracy"],
    )
    model.summary()

    model_path = model_dir / "face_classifier.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            model_path, monitor="val_loss", save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=12,
            start_from_epoch=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(report_dir / "training_history.csv"),
    ]

    train_ds = make_dataset(
        frames["train"],
        class_to_index,
        training=True,
        batch_size=args.batch_size,
        weights=sample_weights(frames["train"], class_names),
        p_gray=args.p_gray,
        mixup=args.mixup,
    )
    val_ds = make_dataset(
        frames["val"],
        class_to_index,
        training=False,
        batch_size=args.batch_size,
        weights=sample_weights(frames["val"], class_names),
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        shuffle=False,
        verbose=2,
    )

    # Evaluación final en el conjunto de prueba (videos nunca vistos durante entrenamiento)
    best_model = tf.keras.models.load_model(model_path)
    test_ds = make_dataset(
        frames["test"], class_to_index, training=False, batch_size=args.batch_size
    )
    test_loss, test_acc = best_model.evaluate(test_ds, verbose=0)
    y_true = np.concatenate([np.argmax(y.numpy(), axis=1) for _, y in test_ds])
    probabilities = predict_tta(best_model, test_ds)
    y_pred = probabilities.argmax(axis=1)
    test_acc = float((y_pred == y_true).mean())  # exactitud con TTA (original + espejo)
    gray_ds = make_dataset(
        frames["test"], class_to_index, training=False, batch_size=args.batch_size, force_gray=True
    )
    gray_acc = float((predict_tta(best_model, gray_ds).argmax(axis=1) == y_true).mean())

    display_list = [labels[name] for name in class_names]
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=display_list,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=display_list,
        zero_division=0,
    )
    video_eval = evaluate_by_video(frames["test"], y_true, probabilities, class_names, labels)

    # Generar gráficas (curvas, matriz de confusión, aciertos y errores)
    plot_training_curves(history.history, report_dir / "training_curves.png")
    plot_confusion_matrix(cm, display_list, report_dir / "confusion_matrix.png")
    correct_idx = np.where(y_pred == y_true)[0]
    incorrect_idx = np.where(y_pred != y_true)[0]
    plot_prediction_grid(
        frames["test"], y_true, y_pred, probabilities, class_names, labels,
        correct_idx, "Predicciones correctas en test", report_dir / "correct_predictions.png",
    )
    plot_prediction_grid(
        frames["test"], y_true, y_pred, probabilities, class_names, labels,
        incorrect_idx, "Predicciones incorrectas en test", report_dir / "incorrect_predictions.png",
    )

    evaluation = {
        "class_names": class_names,
        "display_names": labels,
        "input_size": list(IMAGE_SIZE),
        "epochs_ran": len(history.history["accuracy"]),
        "test_images": int(len(y_true)),
        "test_videos": int(frames["test"].video_id.nunique()),
        "test_loss": float(test_loss),
        "frame_accuracy": float(test_acc),
        "frame_accuracy_grayscale": gray_acc,
        "augmentation": {"p_gray": args.p_gray, "mixup_alpha": args.mixup, "label_smoothing": args.label_smoothing},
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "video_level_evaluation": video_eval,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "minimum_confidence_for_inference": args.min_confidence,
    }
    (report_dir / "evaluation.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # Calcular centroides de embeddings (solo con train, sin fuga de datos) para rechazo open-set
    emb_extractor = tf.keras.Model(
        inputs=best_model.input,
        outputs=[
            best_model.get_layer("global_avg_pool").output,
            best_model.get_layer("dense_lrelu").output,
        ],
    )
    train_eval_ds = make_dataset(
        frames["train"], class_to_index, training=False, batch_size=args.batch_size
    )
    g1, d1 = emb_extractor.predict(train_eval_ds.map(lambda x, *_: x), verbose=0)
    g2, d2 = emb_extractor.predict(train_eval_ds.map(lambda x, *_: tf.image.flip_left_right(x)), verbose=0)
    train_gap, train_dense = (g1 + g2) / 2.0, (d1 + d2) / 2.0  # mismo TTA que en la cámara
    train_gap = train_gap / (np.linalg.norm(train_gap, axis=1, keepdims=True) + 1e-8)
    train_dense = train_dense / (np.linalg.norm(train_dense, axis=1, keepdims=True) + 1e-8)
    train_labels_arr = frames["train"]["label"].to_numpy()
    gap_centroids: dict[str, list[float]] = {}
    dense_centroids: dict[str, list[float]] = {}
    for cls in class_names:
        if cls == "desconocido":
            continue
        mask = train_labels_arr == cls
        cg = train_gap[mask].mean(axis=0)
        cg /= np.linalg.norm(cg) + 1e-8
        cd = train_dense[mask].mean(axis=0)
        cd /= np.linalg.norm(cd) + 1e-8
        gap_centroids[cls] = [round(float(v), 6) for v in cg]
        dense_centroids[cls] = [round(float(v), 6) for v in cd]

    (model_dir / "class_names.json").write_text(
        json.dumps({
            "classes": class_names,
            "display_names": labels,
            "reject_classes": [c for c in class_names if c == "desconocido"],
            "input_size": list(IMAGE_SIZE),
            "minimum_confidence": args.min_confidence,
            "minimum_gap_similarity": 0.78,
            "minimum_dense_similarity": 0.74,
            "gap_centroids": gap_centroids,
            "dense_centroids": dense_centroids,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Umbral de confianza para la cámara, calibrado con validación (no con test)
    calibrar(model_path, model_dir / "class_names.json", metadata_path, report_dir / "split_manifest.json")

    print("\n=== Reporte de clasificación (Test — videos no vistos) ===")
    print(report_text)
    print(f"Test loss: {test_loss:.4f} | Frame accuracy: {test_acc * 100:.2f}% | Macro F1: {evaluation['macro_f1']:.4f}")
    print(f"Exactitud en blanco y negro (mismos videos de test): {gray_acc * 100:.2f}%")
    print(
        f"Exactitud por video (voto promedio): "
        f"{video_eval['correct_videos']}/{video_eval['total_videos']} "
        f"({video_eval['video_accuracy'] * 100:.1f}%)"
    )
    for item in video_eval["videos"]:
        status = "OK" if item["correct"] else "ERROR"
        print(
            f"  [{status}] {item['source_video']} -> Pred: {item['predicted_class']} "
            f"(conf media {item['mean_confidence']:.2f}) | Real: {item['true_class']} ({item['frames']} frames)"
        )
    print(f"\nModelo guardado en: {model_path}")
    print(f"Reportes y gráficas guardados en: {report_dir}")


if __name__ == "__main__":
    main()
