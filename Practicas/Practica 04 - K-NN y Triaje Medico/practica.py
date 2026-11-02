"""
Práctica 04 — K-Vecinos Más Cercanos (k-NN), Distancia Euclidiana y Triaje Médico.

Basada en https://ealcaraz85.github.io/IA.io/:
- K-Vecinos Más Cercanos (k-NN) y Distancia Euclidiana
- Aprendizaje automático con casos aplicados — Caso 1: triaje de diabetes
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "salidas"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def distancia_euclidiana(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.sum((a - b) ** 2)))


def knn_desde_cero(X_train: np.ndarray, y_train: np.ndarray, X_query: np.ndarray, k: int = 5) -> np.ndarray:
    """Clasificador k-NN puro en NumPy usando distancia euclidiana."""
    preds = []
    for x in X_query:
        dists = np.sqrt(np.sum((X_train - x) ** 2, axis=1))
        vecinos_idx = np.argsort(dists)[:k]
        votos = Counter(y_train[vecinos_idx].tolist())
        # En empate, gana la etiqueta menor (convención sklearn)
        ganador = sorted(votos.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        preds.append(ganador)
    return np.array(preds, dtype=int)


def generar_datos_diabetes(n: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    glucosa = rng.normal(112, 26, n).clip(70, 220)
    imc = rng.normal(27.5, 5.0, n).clip(18, 45)
    edad = rng.integers(25, 75, n)
    # Variable en escala muy distinta (miles) para demostrar la trampa del escalado
    pasos_diarios = rng.normal(6500, 2200, n).clip(1200, 14000)

    riesgo = ((glucosa > 126) | ((imc > 30) & (edad > 50))).astype(int)
    flip = rng.random(n) < 0.08
    riesgo = np.where(flip, 1 - riesgo, riesgo)

    return pd.DataFrame(
        {
            "glucosa": np.round(glucosa, 1),
            "imc": np.round(imc, 1),
            "edad": edad,
            "pasos_diarios": np.round(pasos_diarios, 0),
            "alto_riesgo": riesgo,
        }
    )


def main():
    print("=" * 72)
    print("PRÁCTICA 04 — K-VECINOS MÁS CERCANOS (k-NN) Y TRIAJE MÉDICO")
    print("=" * 72)

    df = generar_datos_diabetes(n=300, seed=42)
    X = df[["glucosa", "imc", "edad"]]
    y = df["alto_riesgo"]

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    # --- 1. Verificación k-NN desde cero vs scikit-learn ---
    print("\n[1] Verificación k-NN desde cero (NumPy) vs scikit-learn (k=5)")
    y_hat_manual = knn_desde_cero(X_tr_s, y_tr.to_numpy(), X_te_s, k=5)
    knn_sk = KNeighborsClassifier(n_neighbors=5, metric="euclidean").fit(X_tr_s, y_tr)
    y_hat_sk = knn_sk.predict(X_te_s)
    coincidencia = float(np.mean(y_hat_manual == y_hat_sk))
    print(f"  Coincidencia exacta manual vs sklearn: {coincidencia:.1%}")
    assert coincidencia == 1.0, "k-NN manual debe coincidir exactamente con sklearn"

    print("  Matriz de confusión (k=5, escalado):")
    cm = confusion_matrix(y_te, y_hat_sk)
    print(cm)
    print(classification_report(y_te, y_hat_sk, target_names=["Bajo riesgo", "Alto riesgo"], digits=3))

    # --- 2. Barrido de k con validación cruzada 5-fold ---
    print("[2] Selección de k con validación cruzada 5-fold (F1)")
    ks = [1, 3, 5, 7, 9, 11, 15]
    cv_means, cv_stds = [], []
    for k in ks:
        pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
        scores = cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="f1")
        cv_means.append(float(scores.mean()))
        cv_stds.append(float(scores.std()))
        print(f"  k={k:2d} -> F1 (CV5) = {scores.mean():.3f} ± {scores.std():.3f}")

    mejor_k = ks[int(np.argmax(cv_means))]
    print(f"  -> Mejor k en validación cruzada: k={mejor_k}")

    # --- 3. Trampa de escalado (variable 'pasos_diarios' en miles) ---
    print("\n[3] Trampa de escalado (EDA antes de k-NN)")
    X_trampa = df[["glucosa", "imc", "edad", "pasos_diarios"]]
    Xt_tr, Xt_te, yt_tr, yt_te = train_test_split(
        X_trampa, y, test_size=0.25, random_state=42, stratify=y
    )

    knn_sin_escalar = KNeighborsClassifier(n_neighbors=mejor_k).fit(Xt_tr, yt_tr)
    pred_sin = knn_sin_escalar.predict(Xt_te)
    f1_sin = float(f1_score(yt_te, pred_sin))
    acc_sin = float(accuracy_score(yt_te, pred_sin))

    pipe_escalado = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=mejor_k))
    pipe_escalado.fit(Xt_tr, yt_tr)
    pred_con = pipe_escalado.predict(Xt_te)
    f1_con = float(f1_score(yt_te, pred_con))
    acc_con = float(accuracy_score(yt_te, pred_con))

    print(f"  SIN StandardScaler (pasos domina la distancia): Acc={acc_sin:.3f}, F1={f1_sin:.3f}")
    print(f"  CON StandardScaler (todas en igual escala):     Acc={acc_con:.3f}, F1={f1_con:.3f}")
    assert f1_con > f1_sin, "El escalado debería mejorar F1 cuando existe una columna en miles"

    # --- 4. Predicción de pacientes nuevos ---
    print("\n[4] Predicción de pacientes nuevos")
    pipe_final = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=mejor_k)).fit(X_tr, y_tr)
    pacientes = pd.DataFrame(
        [
            {"glucosa": 142.0, "imc": 31.5, "edad": 55},
            {"glucosa": 92.0, "imc": 22.8, "edad": 30},
        ]
    )
    preds_pac = pipe_final.predict(pacientes)
    probs_pac = pipe_final.predict_proba(pacientes)[:, 1]
    for i, row in pacientes.iterrows():
        etiqueta = "ALTO RIESGO" if preds_pac[i] == 1 else "BAJO RIESGO"
        print(
            f"  Paciente {i+1} (glucosa={row['glucosa']}, imc={row['imc']}, edad={int(row['edad'])}) "
            f"-> {etiqueta} (P(riesgo)={probs_pac[i]:.2f})"
        )

    # --- Gráfica 1: Barrido de k y efecto de StandardScaler ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].errorbar(ks, cv_means, yerr=cv_stds, fmt="o-", capsize=4, color="#1d4ed8", lw=2)
    axes[0].axvline(mejor_k, color="#16a34a", ls="--", label=f"Mejor k = {mejor_k}")
    axes[0].set_title("Selección de k (Validación Cruzada 5-fold)")
    axes[0].set_xlabel("Número de vecinos (k)")
    axes[0].set_ylabel("F1-Score (CV)")
    axes[0].set_xticks(ks)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    etiquetas = ["Sin StandardScaler\n(trampa de escala)", "Con StandardScaler\n(Pipeline)"]
    x_pos = np.arange(len(etiquetas))
    w = 0.34
    axes[1].bar(x_pos - w / 2, [acc_sin, acc_con], w, label="Accuracy", color="#3b82f6")
    axes[1].bar(x_pos + w / 2, [f1_sin, f1_con], w, label="F1-Score", color="#10b981")
    for idx, (a, f) in enumerate([(acc_sin, f1_sin), (acc_con, f1_con)]):
        axes[1].text(idx - w / 2, a + 0.02, f"{a:.2f}", ha="center", fontsize=9)
        axes[1].text(idx + w / 2, f + 0.02, f"{f:.2f}", ha="center", fontsize=9)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(etiquetas)
    axes[1].set_title("Impacto del escalado con variable en miles")
    axes[1].legend()
    axes[1].grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "knn_barrido_k_y_escalado.png", dpi=150)
    plt.close(fig)

    # --- Gráfica 2: Fronteras de decisión 2D (glucosa vs IMC) para k=1 vs k=9 ---
    X2 = df[["glucosa", "imc"]].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    xx, yy = np.meshgrid(np.linspace(68, 222, 180), np.linspace(17, 46, 180))
    for ax, k_val, desc in [
        (axes[0], 1, "k = 1 (frontera irregular / alta varianza)"),
        (axes[1], 9, "k = 9 (frontera suavizada / menor varianza)"),
    ]:
        p2 = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k_val)).fit(X2, y)
        Z = p2.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.25, cmap="coolwarm")
        ax.scatter(X2[y == 0, 0], X2[y == 0, 1], c="#2563eb", s=18, alpha=0.75, label="Bajo riesgo")
        ax.scatter(X2[y == 1, 0], X2[y == 1, 1], c="#dc2626", s=18, alpha=0.75, label="Alto riesgo")
        ax.set_title(desc)
        ax.set_xlabel("Glucosa (mg/dL)")
        ax.set_ylabel("IMC")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "frontera_knn_2d.png", dpi=150)
    plt.close(fig)

    resumen = {
        "n_pacientes": int(len(df)),
        "coincidencia_manual_vs_sklearn": coincidencia,
        "mejor_k_cv5": mejor_k,
        "f1_cv5_por_k": {str(k): round(m, 4) for k, m in zip(ks, cv_means)},
        "comparativa_escalado": {
            "sin_scaler": {"accuracy": round(acc_sin, 4), "f1": round(f1_sin, 4)},
            "con_scaler": {"accuracy": round(acc_con, 4), "f1": round(f1_con, 4)},
        },
        "predicciones_nuevos_pacientes": [
            {
                "glucosa": float(pacientes.iloc[i]["glucosa"]),
                "imc": float(pacientes.iloc[i]["imc"]),
                "edad": int(pacientes.iloc[i]["edad"]),
                "prediccion_alto_riesgo": int(preds_pac[i]),
                "probabilidad_alto_riesgo": round(float(probs_pac[i]), 4),
            }
            for i in range(len(pacientes))
        ],
    }
    resumen_path = OUT_DIR / "resumen.json"
    resumen_path.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResumen guardado en: {resumen_path}")


if __name__ == "__main__":
    main()
