"""Afinado rápido: parte del modelo de 6 clases (entrenado desde cero por nosotros) y le agrega TSUNAMI
usando el dataset propio, sin volver a entrenar 3 horas.

No usa pesos de terceros: los pesos de partida son los de models/cnn_6clases.keras.

Clases: 0 terremoto | 1 inundación | 2 tornado/huracán | 3 incendio | 4 deslave | 5 sin desastre | 6 tsunami

Datos (todos en cache/):
  dron    = DisasterView      train.npz / val.npz / test.npz        (split por video)
  calle   = MEDIC             medic_{train,val,test}.npz            (split oficial)
  usuario = dataset propio    usuario_{train,val,test}.npz          (split por grupo; sin frames del video de prueba)

Cada época toma --muestras imágenes con muestreo ponderado: todas las clases pesan igual y, dentro de cada clase,
cada origen (dron / calle / usuario) pesa igual. Así una época es corta, pero ve de todo.
La mejor época se elige con el PROMEDIO de exactitud en las tres validaciones. Test se usa una sola vez al final.

Uso:  .venv311/bin/python src/afinar_7clases.py
"""
from __future__ import annotations
import argparse, json, os, time
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score

CLASSES = ["earthquake", "flood", "storm", "fire", "landslide", "no_disaster", "tsunami"]
NOMBRES = ["terremoto", "inundación", "tornado/huracán", "incendio", "deslave", "sin desastre", "tsunami"]
N = len(CLASSES)
CACHE_SIZE = (144, 256)
ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(ROOT / "cache"))
ap.add_argument("--base", default=str(ROOT / "models" / "cnn_6clases.keras"))
ap.add_argument("--out", default=str(ROOT / "models"))
ap.add_argument("--reports", default=str(ROOT / "reports" / "tables"))
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--muestras", type=int, default=14000, help="imágenes por época")
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=5e-4)
ap.add_argument("--mixup", type=float, default=0.2)
ap.add_argument("--tag", default="7clases")
args = ap.parse_args()
D = Path(args.data); OUT = Path(args.out); REP = Path(args.reports)
OUT.mkdir(parents=True, exist_ok=True); REP.mkdir(parents=True, exist_ok=True)
tf.keras.utils.set_random_seed(7)


def load(n):
    d = np.load(D / f"{n}.npz"); return d["X"], d["y"].astype(np.int32), d["vid"]


ORIGENES = {"dron": ("train", "val", "test"), "calle": ("medic_train", "medic_val", "medic_test"),
            "usuario": ("usuario_train", "usuario_val", "usuario_test")}
train = {o: load(a[0]) for o, a in ORIGENES.items()}
val = {o: load(a[1]) for o, a in ORIGENES.items()}
for o in ORIGENES:
    print(f"{o:8s} train {np.bincount(train[o][1], minlength=N)}  val {np.bincount(val[o][1], minlength=N)}", flush=True)
# validación más chica para que cada época sea rápida (fija, misma para todas las épocas)
rng = np.random.default_rng(0)
for o in ("dron", "calle"):
    X, y, v = val[o]; idx = np.sort(rng.choice(len(y), min(1500, len(y)), replace=False)); val[o] = (X[idx], y[idx], v[idx])

# Probabilidad de muestreo de cada imagen de entrenamiento
pool = []  # (origen, índice, prob)
pesos = {}
for o, (X, y, v) in train.items():
    _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    pesos[o] = (1.0 / cnt[inv]) ** 0.5  # frames de un mismo video/grupo no dominan
for c in range(N):
    con = [o for o in ORIGENES if (train[o][1] == c).any()]
    for o in con:
        m = train[o][1] == c
        pesos[o][m] *= 1.0 / (len(con) * pesos[o][m].sum())
ref = [(o, i) for o in ORIGENES for i in range(len(train[o][1]))]
prob = np.concatenate([pesos[o] for o in ORIGENES]); prob /= prob.sum()
print("peso total por origen:", {o: round(float(pesos[o].sum() / sum(p.sum() for p in pesos.values())), 3) for o in ORIGENES}, flush=True)


def gen_train():
    while True:
        elegidos = np.random.default_rng().choice(len(ref), args.muestras, p=prob)
        for i in range(0, args.muestras - args.batch + 1, args.batch):
            lote = [ref[k] for k in elegidos[i:i + args.batch]]
            yield (np.stack([train[o][0][j] for o, j in lote]), np.array([train[o][1][j] for o, j in lote], np.int32))


augment = tf.keras.Sequential([
    tf.keras.layers.RandomCrop(int(CACHE_SIZE[0] * 0.85), int(CACHE_SIZE[1] * 0.85)),
    tf.keras.layers.Resizing(96, 176),
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.04),
    tf.keras.layers.RandomBrightness(0.15),
    tf.keras.layers.RandomContrast(0.2),
])


def mezclar(x, t):
    n = tf.shape(x)[0]
    g1 = tf.random.gamma([n], args.mixup); g2 = tf.random.gamma([n], args.mixup)
    lam = g1 / (g1 + g2); idx = tf.random.shuffle(tf.range(n))
    lx = tf.reshape(lam, [-1, 1, 1, 1]); lt = tf.reshape(lam, [-1, 1])
    return lx * x + (1 - lx) * tf.gather(x, idx), lt * t + (1 - lt) * tf.gather(t, idx)


ds = tf.data.Dataset.from_generator(gen_train, output_signature=(
    tf.TensorSpec((None, *CACHE_SIZE, 3), tf.uint8), tf.TensorSpec((None,), tf.int32)))
ds = ds.map(lambda x, t: mezclar(augment(tf.cast(x, tf.float32), training=True), tf.one_hot(t, N)),
            num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)

# Modelo: mismo cuerpo que el de 6 clases, capa final de 7 salidas (las 6 viejas se copian).
base = tf.keras.models.load_model(args.base)
H, W = base.input_shape[1:3]
penultima = base.layers[-2].output
salida = tf.keras.layers.Dense(N, activation="softmax", name="salida_7")(penultima)
model = tf.keras.Model(base.input, salida, name="cnn_desastres_7clases")
w_old, b_old = base.layers[-1].get_weights()
w_new, b_new = model.layers[-1].get_weights()
w_new[:, :6] = w_old; b_new[:6] = b_old
w_new[:, 6] = w_old[:, 1] * 0.5; b_new[6] = b_old[1] - 1.0  # tsunami arranca parecido a inundación, pero menos probable
model.layers[-1].set_weights([w_new, b_new])

steps = args.muestras // args.batch
sched = tf.keras.optimizers.schedules.CosineDecay(args.lr * 0.1, decay_steps=steps * args.epochs,
                                                  warmup_target=args.lr, warmup_steps=steps)
model.compile(optimizer=tf.keras.optimizers.AdamW(sched, weight_decay=1e-4),
              loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1), metrics=["accuracy"])
resize = tf.keras.layers.Resizing(H, W)


def predecir(m, X, tta=False):
    ps = []
    for i in range(0, len(X), 256):
        b = X[i:i + 256]
        vistas = [b, b[:, :, ::-1], b[:, 11:133, 19:237]] if tta else [b]
        ps.append(np.mean([m(resize(tf.cast(v, tf.float32)), training=False).numpy() for v in vistas], axis=0))
    return np.concatenate(ps)


ckpt = OUT / f"cnn_{args.tag}.keras"


class ValPorOrigen(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__(); self.mejor = -1; self.hist = []

    def on_epoch_end(self, epoch, logs=None):
        acc = {o: float((predecir(self.model, X).argmax(1) == y).mean()) for o, (X, y, _) in val.items()}
        prom = float(np.mean(list(acc.values())))
        self.hist.append({"epoca": epoch + 1, **acc, "promedio": prom, "train_acc": float(logs["accuracy"])})
        guardo = prom > self.mejor
        if guardo:
            self.mejor = prom; self.model.save(ckpt)
        print(f"  val por origen {json.dumps({k: round(v, 3) for k, v in acc.items()})} promedio {prom:.3f}"
              + ("  <- mejor, guardado" if guardo else ""), flush=True)


cb = ValPorOrigen()
t0 = time.time()
model.fit(ds, steps_per_epoch=steps, epochs=args.epochs, callbacks=[cb], verbose=2)
print("tiempo", round(time.time() - t0), "s", flush=True)
(REP / f"entrenamiento_{args.tag}.json").write_text(json.dumps(cb.hist, indent=2))
(OUT / f"cnn_{args.tag}.json").write_text(json.dumps({"classes": CLASSES, "nombres": NOMBRES}, ensure_ascii=False, indent=2))
del train

best = tf.keras.models.load_model(ckpt)
res = {"args": vars(args), "nombres": NOMBRES, "val": cb.hist}
for o, a in ORIGENES.items():
    X, y, v = load(a[2])
    p = predecir(best, X, tta=True); pred = p.argmax(1)
    presentes = sorted(set(y.tolist()))
    r = {"n": int(len(y)), "accuracy": float((pred == y).mean()),
         "macro_f1": float(f1_score(y, pred, labels=presentes, average="macro")),
         "recall": {NOMBRES[c]: float((pred[y == c] == c).mean()) for c in presentes},
         "confusion_matrix": confusion_matrix(y, pred, labels=range(N)).tolist()}
    if o == "dron":
        r["accuracy_solo_4_clases"] = float((p[:, :4].argmax(1) == y).mean())
        vids = np.unique(v)
        r["video_accuracy"] = float(np.mean([p[v == x].mean(0).argmax() == y[v == x][0] for x in vids]))
    res[f"{o}_test"] = r
    print(f"TEST {o}: " + json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items() if k != "confusion_matrix"},
                                     ensure_ascii=False), flush=True)
(REP / f"resultados_{args.tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
