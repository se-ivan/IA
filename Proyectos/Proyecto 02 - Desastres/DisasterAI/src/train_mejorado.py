"""CNN mejorada (desde cero, sin pesos preentrenados) para clasificar escenas de desastre.

- Usa el split oficial por video de DisasterView (split_manifest.json): ningún video aparece
  en más de un conjunto, así que la prueba mide generalización a videos nuevos.
- Test se usa una sola vez, al final. La selección del mejor modelo (época) y de TTA se hizo con val.
- Antes de correrlo:  .venv311/bin/python src/preparar_datos.py   (crea cache/*.npz)
- Entrenar:           .venv311/bin/python src/train_mejorado.py   (~24 épocas)
"""
from __future__ import annotations
import argparse, json, os, time
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score, balanced_accuracy_score

CLASSES = ["earthquake", "flood", "tornado", "wildfire"]
CACHE_SIZE = (144, 256)  # alto, ancho (conserva proporción 16:9)
SEED = 42

ap = argparse.ArgumentParser()
ROOT = Path(__file__).resolve().parents[1]
ap.add_argument("--data", default=str(ROOT / "cache"))
ap.add_argument("--out", default=str(ROOT / "models"))
ap.add_argument("--reports", default=str(ROOT / "reports" / "tables"))
ap.add_argument("--epochs", type=int, default=24)
ap.add_argument("--size", type=int, nargs=2, default=[96, 176])
ap.add_argument("--width", type=int, default=32)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--tag", default="mejorada")
ap.add_argument("--extra", nargs="*", default=[], help="npz adicionales (p. ej. cache/extra_aider.npz) que se suman SOLO a entrenamiento")
ap.add_argument("--mixup", type=float, default=0.2)
ap.add_argument("--peso-video", type=float, default=0.5, help="0=sin ajuste, 0.5=1/sqrt(frames del video), 1=cada video pesa igual")
args = ap.parse_args()
H, W = args.size
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
REP = Path(args.reports); REP.mkdir(parents=True, exist_ok=True)
tf.keras.utils.set_random_seed(SEED)

def load(split):
    d = np.load(Path(args.data) / f"{split}.npz")
    return d["X"], d["y"], d["vid"]

Xtr, ytr, vtr = load("train"); Xva, yva, vva = load("val"); Xte, yte, vte = load("test")
for extra in args.extra:
    # Datos externos: solo se agregan a entrenamiento; val y test siguen siendo 100% DisasterView.
    d = np.load(extra)
    Xtr = np.concatenate([Xtr, d["X"]]); ytr = np.concatenate([ytr, d["y"]]); vtr = np.concatenate([vtr, d["vid"]])
    print("extra", extra, len(d["y"]), "imagenes", np.bincount(d["y"], minlength=4), flush=True)
assert not (set(vtr) & set(vte)) and not (set(vtr) & set(vva)) and not (set(vva) & set(vte)), "fuga: videos compartidos"
print("train", np.bincount(ytr), "val", np.bincount(yva), "test", np.bincount(yte), flush=True)

# Peso por muestra: balancea clases (tornado tiene 4x más frames que earthquake) y evita que los videos largos dominen el entrenamiento.
_, inv, nframes = np.unique(vtr, return_inverse=True, return_counts=True)
sw = (1.0 / nframes[inv]) ** args.peso_video
for c in range(4):
    sw[ytr == c] *= 1.0 / sw[ytr == c].sum()
sw = (sw * len(sw) / sw.sum()).astype(np.float32)

augment = tf.keras.Sequential([
    tf.keras.layers.RandomCrop(int(CACHE_SIZE[0] * 0.85), int(CACHE_SIZE[1] * 0.85)),
    tf.keras.layers.Resizing(H, W),
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.04),
    tf.keras.layers.RandomBrightness(0.15),
    tf.keras.layers.RandomContrast(0.2),
], name="aumentacion")
resize_eval = tf.keras.layers.Resizing(H, W)

def mezclar(x, t, w):
    # Mixup: combina pares de imágenes y etiquetas; reduce el sobreajuste a videos concretos.
    if args.mixup <= 0:
        return x, t, w
    n = tf.shape(x)[0]
    g1 = tf.random.gamma([n], args.mixup); g2 = tf.random.gamma([n], args.mixup)
    lam = g1 / (g1 + g2)
    idx = tf.random.shuffle(tf.range(n))
    lx = tf.reshape(lam, [-1, 1, 1, 1]); lt = tf.reshape(lam, [-1, 1])
    return (lx * x + (1 - lx) * tf.gather(x, idx), lt * t + (1 - lt) * tf.gather(t, idx),
            lam * w + (1 - lam) * tf.gather(w, idx))

def make_ds(X, y, training):
    if training:
        ds = tf.data.Dataset.from_tensor_slices((X, y, sw))
        ds = ds.shuffle(len(X), seed=SEED, reshuffle_each_iteration=True).batch(args.batch, drop_remainder=True)
        ds = ds.map(lambda x, t, w: mezclar(augment(tf.cast(x, tf.float32), training=True), tf.one_hot(t, 4), w),
                    num_parallel_calls=tf.data.AUTOTUNE)
        return ds.prefetch(tf.data.AUTOTUNE)
    ds = tf.data.Dataset.from_tensor_slices((X, y)).batch(args.batch)
    ds = ds.map(lambda x, t: (resize_eval(tf.cast(x, tf.float32)), tf.one_hot(t, 4)), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)

def conv_bn(x, f, k=3, s=1):
    x = tf.keras.layers.Conv2D(f, k, strides=s, padding="same", use_bias=False,
                               kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = tf.keras.layers.BatchNormalization()(x)
    return tf.keras.layers.Activation("swish")(x)

def bloque(x, f):
    # Dos convoluciones con conexión de atajo (skip) para entrenar redes más profundas desde cero.
    atajo = x
    x = conv_bn(x, f)
    x = tf.keras.layers.Conv2D(f, 3, padding="same", use_bias=False, kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = tf.keras.layers.BatchNormalization()(x)
    if atajo.shape[-1] != f:
        atajo = tf.keras.layers.Conv2D(f, 1, use_bias=False)(atajo)
        atajo = tf.keras.layers.BatchNormalization()(atajo)
    x = tf.keras.layers.Activation("swish")(tf.keras.layers.Add()([x, atajo]))
    return x

def build():
    w = args.width
    inp = tf.keras.Input((H, W, 3))
    x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(inp)
    x = conv_bn(x, w, 3, 2)                  # 56x96
    for i, f in enumerate([w, 2 * w, 4 * w, 8 * w]):
        x = bloque(x, f)
        x = tf.keras.layers.MaxPooling2D()(x)  # 28x48 -> 14x24 -> 7x12 -> 3x6
    x = conv_bn(x, 8 * w, 3)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    out = tf.keras.layers.Dense(4, activation="softmax")(x)
    return tf.keras.Model(inp, out, name="cnn_desastres_mejorada")

model = build()
model.summary(print_fn=lambda s: None)
print("parametros", model.count_params(), flush=True)
train_ds = make_ds(Xtr, ytr, True)
steps = len(Xtr) // args.batch
sched = tf.keras.optimizers.schedules.CosineDecay(args.lr * 0.1, decay_steps=steps * args.epochs,
                                                  warmup_target=args.lr, warmup_steps=steps * 2)
model.compile(optimizer=tf.keras.optimizers.AdamW(sched, weight_decay=1e-4),
              loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1), metrics=["accuracy"])
ckpt = OUT / f"cnn_{args.tag}.keras"
cbs = [tf.keras.callbacks.ModelCheckpoint(ckpt, monitor="val_accuracy", save_best_only=True),
       tf.keras.callbacks.CSVLogger(REP / f"entrenamiento_{args.tag}.csv")]
t0 = time.time()
hist = model.fit(train_ds, validation_data=make_ds(Xva, yva, False), epochs=args.epochs,
                 callbacks=cbs, verbose=2)
print("tiempo", time.time() - t0, flush=True)

best = tf.keras.models.load_model(ckpt)
def predecir_tta(X):
    # Test-time augmentation: promedia la imagen original, espejada y un recorte central.
    # Se eligió porque mejoró la exactitud en VALIDACIÓN (66.1% -> 67.2%), no por mirar test.
    ps = []
    for i in range(0, len(X), 256):
        b = X[i:i + 256]
        vistas = [b, b[:, :, ::-1], b[:, 11:133, 19:237]]
        ps.append(np.mean([best(resize_eval(tf.cast(v, tf.float32)), training=False).numpy() for v in vistas], axis=0))
    return np.concatenate(ps)

def evaluar(X, y, v, nombre):
    p = predecir_tta(X)
    pred = p.argmax(1)
    res = {"accuracy": float((pred == y).mean()), "macro_f1": float(f1_score(y, pred, average="macro")),
           "balanced_accuracy": float(balanced_accuracy_score(y, pred))}
    # Votación por video: promedio de probabilidades de todos los frames de un mismo video.
    vids = np.unique(v); vy, vp = [], []
    for vid in vids:
        m = v == vid; vy.append(y[m][0]); vp.append(p[m].mean(0).argmax())
    vy, vp = np.array(vy), np.array(vp)
    res.update(video_accuracy=float((vy == vp).mean()), video_macro_f1=float(f1_score(vy, vp, average="macro")), n_videos=int(len(vids)))
    res["report"] = classification_report(y, pred, target_names=CLASSES, output_dict=True, zero_division=0)
    res["confusion_matrix"] = confusion_matrix(y, pred, labels=range(4)).tolist()
    print(nombre, json.dumps({k: v for k, v in res.items() if k not in ("report",)}, indent=1), flush=True)
    return res
r = {"args": vars(args), "epochs": len(hist.epoch), "val": evaluar(Xva, yva, vva, "VAL"), "test": evaluar(Xte, yte, vte, "TEST")}
(REP / f"resultados_{args.tag}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2))
