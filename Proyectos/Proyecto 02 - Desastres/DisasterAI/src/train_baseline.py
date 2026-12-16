"""Train a from-scratch disaster-scene classifier on DisasterView frames.

Images are split by source-video directory to reduce near-duplicate leakage.
This is an image classifier, not a bounding-box detector.
"""
from __future__ import annotations

import json
import os
import random
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "Dataset" / "datasets" / "disasterview" / "disasterview-raw" / "images"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 5
MAX_SAMPLES_PER_CLASS = {"train": 700, "val": 250, "test": 250}
SEED = 42
CLASSES = ["earthquake", "flood", "tornado", "wildfire"]
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def index_and_split():
    random.seed(SEED)
    records: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for class_name in CLASSES:
        class_dir = SOURCE / class_name
        for video_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
            files = [p for p in video_dir.rglob("*") if p.suffix.lower() in EXTENSIONS]
            for path in files:
                records[class_name].append((str(path), video_dir.name))

    train_paths, train_labels, val_paths, val_labels, test_paths, test_labels = [], [], [], [], [], []
    summary = {}
    for class_id, class_name in enumerate(CLASSES):
        by_group: dict[str, list[str]] = defaultdict(list)
        for path, group in records[class_name]:
            by_group[group].append(path)
        groups = sorted(by_group)
        random.Random(SEED + class_id).shuffle(groups)
        if len(groups) < 3:
            raise ValueError(f"Se requieren al menos 3 grupos de origen para {class_name}; hay {len(groups)}")
        n_test = max(1, round(len(groups) * 0.15))
        n_val = max(1, round(len(groups) * 0.15))
        test_groups = set(groups[:n_test])
        val_groups = set(groups[n_test:n_test + n_val])
        buckets = {"train": [], "val": [], "test": []}
        counts = {"groups": len(groups), "available_train": 0, "available_val": 0, "available_test": 0}
        for group, paths in by_group.items():
            if group in test_groups:
                split = "test"
            elif group in val_groups:
                split = "val"
            else:
                split = "train"
            buckets[split].extend(paths)
            counts[f"available_{split}"] += len(paths)
        for split, dest_paths, dest_labels in (
            ("train", train_paths, train_labels),
            ("val", val_paths, val_labels),
            ("test", test_paths, test_labels),
        ):
            candidates = buckets[split]
            random.Random(SEED + class_id * 100 + len(split)).shuffle(candidates)
            selected = candidates[:MAX_SAMPLES_PER_CLASS[split]]
            dest_paths.extend(selected)
            dest_labels.extend([class_id] * len(selected))
            counts[split] = len(selected)
        summary[class_name] = counts

    def shuffle_pair(paths, labels):
        idx = np.arange(len(paths))
        np.random.default_rng(SEED).shuffle(idx)
        return np.asarray(paths)[idx], np.asarray(labels, dtype=np.int32)[idx]

    train_paths, train_labels = shuffle_pair(train_paths, train_labels)
    val_paths, val_labels = shuffle_pair(val_paths, val_labels)
    test_paths, test_labels = shuffle_pair(test_paths, test_labels)
    return (train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels), summary


def make_dataset(paths, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(min(len(paths), 4096), seed=SEED, reshuffle_each_iteration=True)

    def load(path, label):
        image = tf.io.read_file(path)
        image = tf.io.decode_image(image, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMG_SIZE)
        return image, tf.one_hot(label, len(CLASSES))

    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def build_model():
    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = tf.keras.layers.Rescaling(1 / 255.0)(inputs)
    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.LeakyReLU(negative_slope=0.1)(x)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="disasterview_cnn_baseline")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def main():
    MODELS.mkdir(exist_ok=True)
    (REPORTS / "tables").mkdir(parents=True, exist_ok=True)
    (REPORTS / "figures").mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(SEED)
    (train, val, test, split_summary) = index_and_split()
    print("Split por video/evento:", json.dumps(split_summary, indent=2), flush=True)
    model = build_model()
    model.summary()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(MODELS / "cnn_disasterview_baseline.keras", monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.CSVLogger(REPORTS / "tables" / "cnn_disasterview_training.csv"),
    ]
    history = model.fit(
        make_dataset(*train, training=True),
        validation_data=make_dataset(*val),
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )
    model = tf.keras.models.load_model(MODELS / "cnn_disasterview_baseline.keras")
    test_ds = make_dataset(*test)
    probabilities = model.predict(test_ds, verbose=1)
    y_true = test[1]
    y_pred = probabilities.argmax(axis=1)
    report = classification_report(y_true, y_pred, labels=range(len(CLASSES)), target_names=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASSES)))
    result = {
        "model": "CNN diseñada desde cero; clasificador de escenas, no detector de cajas",
        "dataset": "DisasterView RAW",
        "classes": CLASSES,
        "image_size": IMG_SIZE,
        "epochs_completed": len(history.epoch),
        "split_by_source_video": split_summary,
        "test_samples": len(y_true),
        "metrics": report,
        "confusion_matrix": cm.tolist(),
        "limitation": "Corrida piloto balanceada y limitada por clase; solo cuatro clases disponibles, no incluye tsunami ni escenas sin desastre. Dominio aéreo/UAV.",
    }
    (REPORTS / "tables" / "cnn_disasterview_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    with (REPORTS / "tables" / "cnn_disasterview_confusion_matrix.csv").open("w") as f:
        f.write("true/predicted," + ",".join(CLASSES) + "\n")
        for name, row in zip(CLASSES, cm):
            f.write(name + "," + ",".join(map(str, row)) + "\n")
    print("TEST:", json.dumps({"accuracy": report["accuracy"], "macro avg": report["macro avg"]}, indent=2), flush=True)
    print("Saved model:", MODELS / "cnn_disasterview_baseline.keras", flush=True)


if __name__ == "__main__":
    main()
