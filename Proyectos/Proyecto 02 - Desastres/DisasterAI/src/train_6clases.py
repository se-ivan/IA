"""CNN de 6 clases (desde cero, sin pesos preentrenados) con fotos de dron y de nivel de calle.

Datos:
  - DisasterView (dron): cache/{train,val,test}.npz  -> crea con src/preparar_datos.py
  - MEDIC (redes sociales, nivel de calle): cache/medic_{train,val,test}.npz -> crea con src/preparar_medic.py

Clases (los índices 0-3 son los mismos de DisasterView, así que sus etiquetas no cambian):
  0 terremoto | 1 inundación | 2 tornado/huracán | 3 incendio | 4 deslave | 5 sin desastre

Reglas para que la evaluación sea honesta:
  - DisasterView: split oficial por video. MEDIC: split oficial train/dev/test del dataset.
  - La época se elige con validación (unión de val de ambos). Test se usa una sola vez al final
    y se reporta por separado: test dron (DisasterView) y test calle (MEDIC).

Uso:  .venv311/bin/python src/train_6clases.py
"""
from __future__ import annotations
import argparse, json, os, time
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score, balanced_accuracy_score

CLASSES = ["earthquake", "flood", "storm", "fire", "landslide", "no_disaster"]
NOMBRES = ["terremoto", "inundación", "tornado/huracán", "incendio", "deslave", "sin desastre"]
N = len(CLASSES)
CACHE_SIZE = (144, 256)
SEED = 42
ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(ROOT / "cache"))
ap.add_argument("--out", default=str(ROOT / "models"))
ap.add_argument("--reports", default=str(ROOT / "reports" / "tables"))
ap.add_argument("--epochs", type=int, default=24)
ap.add_argument("--size", type=int, nargs=2, default=[96, 176])
ap.add_argument("--width", type=int, default=32)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--mixup", type=float, default=0.2)
ap.add_argument("--peso-video", type=float, default=0.5)
ap.add_argument("--peso-calle", type=float, default=0.5,
                help="fracción del peso de cada clase que va a fotos de calle (MEDIC) vs. dron (DisasterView)")
ap.add_argument("--tag", default="6clases")
ap.add_argument("--continuar", default=None,
                help="modelo .keras para seguir entrenando (p. ej. si se cortó la corrida); usa --lr como tasa inicial sin calentamiento")
ap.add_argument("--mejor-val", type=float, default=None, help="con --continuar: solo guarda si supera esta exactitud de validación")
ap.add_argument("--max-pasos", type=int, default=0, help="solo para pruebas rápidas: limita pasos por época")
args = ap.parse_args()
H, W = args.size
D = Path(args.data)
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
REP = Path(args.reports); REP.mkdir(parents=True, exist_ok=True)
tf.keras.utils.set_random_seed(SEED)


def load(nombre):
    d = np.load(D / f"{nombre}.npz")
    return d["X"], d["y"].astype(np.int32), d["vid"]


# Test se carga hasta el final (ahorra memoria y garantiza que no se toca durante el entrenamiento).
conjuntos = {}
for split in ("train", "val"):
    conjuntos[f"dron_{split}"] = load(split)
    conjuntos[f"calle_{split}"] = load(f"medic_{split}")
for k, (X, y, v) in conjuntos.items():
    print(f"{k:12s} {len(y):6d} imágenes  por clase {np.bincount(y, minlength=N)}", flush=True)

Xd, yd, vd = conjuntos.pop("dron_train"); Xc, yc, vc = conjuntos.pop("calle_train")
Xtr = np.concatenate([Xd, Xc]); ytr = np.concatenate([yd, yc]); vtr = np.concatenate([vd, vc])
es_calle = np.r_[np.zeros(len(yd), bool), np.ones(len(yc), bool)]
del Xd, Xc
assert not set(vtr) & set(conjuntos["dron_val"][2]), "fuga: videos de DisasterView compartidos"
assert not set(vtr) & set(conjuntos["calle_val"][2]), "fuga: imágenes de MEDIC compartidas"

# Peso por muestra:
#  - frames de un mismo video de dron pesan 1/sqrt(frames del video) (no dominan los videos largos);
#  - dentro de cada clase, una fracción fija del peso va a calle y otra a dron, si la clase tiene ambas;
#  - todas las clases pesan lo mismo.
_, inv, nframes = np.unique(vtr, return_inverse=True, return_counts=True)
sw = (1.0 / nframes[inv]) ** args.peso_video
for c in range(N):
    m = ytr == c
    tiene = [es_calle[m].any(), (~es_calle[m]).any()]
    for calle, frac in ((True, args.peso_calle), (False, 1 - args.peso_calle)):
        mm = m & (es_calle == calle)
        if mm.any():
            sw[mm] *= (frac if all(tiene) else 1.0) / sw[mm].sum()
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
    # Mixup (igual que en train_mejorado.py).
    if args.mixup <= 0:
        return x, t, w
    n = tf.shape(x)[0]
    g1 = tf.random.gamma([n], args.mixup); g2 = tf.random.gamma([n], args.mixup)
    lam = g1 / (g1 + g2)
    idx = tf.random.shuffle(tf.range(n))
    lx = tf.reshape(lam, [-1, 1, 1, 1]); lt = tf.reshape(lam, [-1, 1])
    return (lx * x + (1 - lx) * tf.gather(x, idx), lt * t + (1 - lt) * tf.gather(t, idx),
            lam * w + (1 - lam) * tf.gather(w, idx))


def lotes(X, y, w=None, barajar=False):
    # Generador por lotes: evita que TensorFlow copie todo el arreglo de imágenes a memoria otra vez.
    def gen():
        idx = np.arange(len(X))
        if barajar:
            np.random.default_rng().shuffle(idx)
        n = (len(idx) // args.batch) * args.batch if barajar else len(idx)
        for i in range(0, n, args.batch):
            j = np.sort(idx[i:i + args.batch])
            yield (X[j], y[j], w[j]) if w is not None else (X[j], y[j])
    sig = [tf.TensorSpec((None, *CACHE_SIZE, 3), tf.uint8), tf.TensorSpec((None,), tf.int32)]
    if w is not None:
        sig.append(tf.TensorSpec((None,), tf.float32))
    return tf.data.Dataset.from_generator(gen, output_signature=tuple(sig))


def ds_train():
    ds = lotes(Xtr, ytr, sw, barajar=True)
    ds = ds.map(lambda x, t, w: mezclar(augment(tf.cast(x, tf.float32), training=True), tf.one_hot(t, N), w),
                num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def ds_eval(X, y):
    return lotes(X, y).map(lambda x, t: (resize_eval(tf.cast(x, tf.float32)), tf.one_hot(t, N)),
                  num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def conv_bn(x, f, k=3, s=1):
    x = tf.keras.layers.Conv2D(f, k, strides=s, padding="same", use_bias=False,
                               kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = tf.keras.layers.BatchNormalization()(x)
    return tf.keras.layers.Activation("swish")(x)


def bloque(x, f):
    atajo = x
    x = conv_bn(x, f)
    x = tf.keras.layers.Conv2D(f, 3, padding="same", use_bias=False, kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = tf.keras.layers.BatchNormalization()(x)
    if atajo.shape[-1] != f:
        atajo = tf.keras.layers.Conv2D(f, 1, use_bias=False)(atajo)
        atajo = tf.keras.layers.BatchNormalization()(atajo)
    return tf.keras.layers.Activation("swish")(tf.keras.layers.Add()([x, atajo]))


def build():
    w = args.width
    inp = tf.keras.Input((H, W, 3))
    x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(inp)
    x = conv_bn(x, w, 3, 2)
    for f in [w, 2 * w, 4 * w, 8 * w]:
        x = bloque(x, f)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = conv_bn(x, 8 * w, 3)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    out = tf.keras.layers.Dense(N, activation="softmax")(x)
    return tf.keras.Model(inp, out, name="cnn_desastres_6clases")


# Validación = unión de val dron + val calle (así la época elegida sirve para ambos tipos de imagen).
Xva = np.concatenate([conjuntos["dron_val"][0], conjuntos["calle_val"][0]])
yva = np.concatenate([conjuntos["dron_val"][1], conjuntos["calle_val"][1]])

model = tf.keras.models.load_model(args.continuar) if args.continuar else build()
print("parametros", model.count_params(), flush=True)
steps = len(Xtr) // args.batch
if args.max_pasos:
    steps = min(steps, args.max_pasos)
if args.continuar:
    # Tramo final del coseno: baja de --lr a 0 en las épocas que faltan.
    sched = tf.keras.optimizers.schedules.CosineDecay(args.lr, decay_steps=steps * args.epochs)
else:
    sched = tf.keras.optimizers.schedules.CosineDecay(args.lr * 0.1, decay_steps=steps * args.epochs,
                                                      warmup_target=args.lr, warmup_steps=steps * 2)
model.compile(optimizer=tf.keras.optimizers.AdamW(sched, weight_decay=1e-4),
              loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1), metrics=["accuracy"])
ckpt = OUT / f"cnn_{args.tag}.keras"
cbs = [tf.keras.callbacks.ModelCheckpoint(ckpt, monitor="val_accuracy", save_best_only=True,
                                          initial_value_threshold=args.mejor_val),
       tf.keras.callbacks.CSVLogger(REP / f"entrenamiento_{args.tag}.csv", append=bool(args.continuar))]
t0 = time.time()
hist = model.fit(ds_train().repeat(), steps_per_epoch=steps, validation_data=ds_eval(Xva, yva),
                 epochs=args.epochs, callbacks=cbs, verbose=2)
print("tiempo", round(time.time() - t0), "s", flush=True)
del Xtr, Xva

best = tf.keras.models.load_model(ckpt)
(OUT / f"cnn_{args.tag}.json").write_text(json.dumps({"classes": CLASSES, "nombres": NOMBRES}, ensure_ascii=False, indent=2))


def predecir_tta(X):
    ps = []
    for i in range(0, len(X), 256):
        b = X[i:i + 256]
        vistas = [b, b[:, :, ::-1], b[:, 11:133, 19:237]]
        ps.append(np.mean([best(resize_eval(tf.cast(v, tf.float32)), training=False).numpy() for v in vistas], axis=0))
    return np.concatenate(ps)


def evaluar(nombre, X, y, v):
    p = predecir_tta(X); pred = p.argmax(1)
    presentes = sorted(set(y.tolist()))
    res = {"n_imagenes": int(len(y)), "accuracy": float((pred == y).mean()),
           "macro_f1": float(f1_score(y, pred, labels=presentes, average="macro")),
           "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
           "report": classification_report(y, pred, labels=range(N), target_names=NOMBRES, output_dict=True, zero_division=0),
           "confusion_matrix": confusion_matrix(y, pred, labels=range(N)).tolist()}
    if nombre.startswith("dron"):
        # Comparación justa con el modelo de 4 clases: solo se acepta una de las 4 clases de dron.
        pred4 = p[:, :4].argmax(1)
        res["accuracy_solo_4_clases"] = float((pred4 == y).mean())
        vids = np.unique(v)
        vy = np.array([y[v == x][0] for x in vids]); vp = np.array([p[v == x].mean(0).argmax() for x in vids])
        res["video_accuracy"] = float((vy == vp).mean()); res["n_videos"] = int(len(vids))
    print(nombre, json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in res.items()
                              if k not in ("report", "confusion_matrix")}), flush=True)
    return res


conjuntos["dron_test"] = load("test"); conjuntos["calle_test"] = load("medic_test")
r = {"args": vars(args), "classes": CLASSES, "nombres": NOMBRES, "epochs": len(hist.epoch)}
for k in ("dron_val", "calle_val", "dron_test", "calle_test"):
    r[k] = evaluar(k, *conjuntos[k])
(REP / f"resultados_{args.tag}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2))
