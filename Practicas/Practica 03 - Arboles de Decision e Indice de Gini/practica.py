"""
Práctica 03 — Árboles de Decisión e Índice de Gini (Iris + Dataset tipo Phaser).

Basada en https://ealcaraz85.github.io/IA.io/ (Árboles de decisión — práctica).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datos"
OUT_DIR = BASE_DIR / "salidas"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def indice_gini(conteos: list[int] | np.ndarray) -> float:
    total = sum(conteos)
    if total == 0:
        return 0.0
    probs = [c / total for c in conteos]
    return 1.0 - sum(p * p for p in probs)


def generar_dataset_phaser(ruta_csv: Path, n: int = 300, seed: int = 42) -> pd.DataFrame:
    """Genera un dataset 2D inspirado en el juego de bala y salto (Phaser)."""
    rng = np.random.default_rng(seed)
    distancia_bala = rng.integers(20, 650, size=n)
    velocidad_bala = rng.integers(280, 560, size=n)
    # Regla realista: saltar cuando la bala está cerca (especialmente si viene rápida)
    umbral_dist = 140 + 0.35 * (velocidad_bala - 280)
    salto = (distancia_bala <= umbral_dist).astype(int)
    # 4% de ruido humano
    ruido = rng.random(n) < 0.04
    salto = np.where(ruido, 1 - salto, salto)
    df = pd.DataFrame(
        {
            "distancia_bala": distancia_bala,
            "velocidad_bala": velocidad_bala,
            "salto": salto,
        }
    )
    df.to_csv(ruta_csv, index=False)
    return df


def main():
    print("=" * 72)
    print("PRÁCTICA 03 — ÁRBOLES DE DECISIÓN E ÍNDICE DE GINI")
    print("=" * 72)

    # --- 1. Ejemplos manuales de Gini ---
    print("\n[1] Índice de Gini: ejemplos del apunte y nodo raíz de Iris")
    ejemplos_gini = {
        "nodo_puro_100_0": indice_gini([100, 0]),
        "nodo_mixto_50_50": indice_gini([50, 50]),
        "nodo_desbalanceado_90_10": indice_gini([90, 10]),
        "raiz_iris_50_50_50": indice_gini([50, 50, 50]),
    }
    for nombre, val in ejemplos_gini.items():
        print(f"  {nombre:26s} -> Gini = {val:.4f}")

    assert abs(ejemplos_gini["nodo_puro_100_0"] - 0.0) < 1e-9
    assert abs(ejemplos_gini["nodo_mixto_50_50"] - 0.5) < 1e-9
    assert abs(ejemplos_gini["nodo_desbalanceado_90_10"] - 0.18) < 1e-9
    assert abs(ejemplos_gini["raiz_iris_50_50_50"] - (2 / 3)) < 1e-9

    # Ganancia Gini en la primera división de Iris: petal width (cm) <= 0.8
    iris = load_iris()
    X, y = iris.data, iris.target
    mask_izq = X[:, 3] <= 0.8
    c_izq = np.bincount(y[mask_izq], minlength=3)
    c_der = np.bincount(y[~mask_izq], minlength=3)
    g_izq = indice_gini(c_izq)
    g_der = indice_gini(c_der)
    g_ponderado = (mask_izq.sum() * g_izq + (~mask_izq).sum() * g_der) / len(y)
    ganancia_raiz = ejemplos_gini["raiz_iris_50_50_50"] - g_ponderado
    print(
        f"  Primera división Iris (petal width <= 0.8): "
        f"izq={c_izq.tolist()} (Gini={g_izq:.3f}), der={c_der.tolist()} (Gini={g_der:.3f}), "
        f"ganancia={ganancia_raiz:.4f}"
    )

    # --- 2. Clasificación con Árbol de Decisión en Iris ---
    print("\n[2] Árbol de Decisión en Iris (train/test 70/30)")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
    clf_iris = DecisionTreeClassifier(criterion="gini", random_state=42)
    clf_iris.fit(X_tr, y_tr)
    y_pred = clf_iris.predict(X_te)
    acc_iris = accuracy_score(y_te, y_pred)
    cm_iris = confusion_matrix(y_te, y_pred)

    print(f"  Accuracy en test: {acc_iris:.4f}")
    print("  Matriz de confusión:\n", cm_iris)
    print("\n  Reglas aprendidas:\n" + export_text(clf_iris, feature_names=list(iris.feature_names)))

    fig, ax = plt.subplots(figsize=(13, 7))
    plot_tree(
        clf_iris,
        feature_names=iris.feature_names,
        class_names=list(iris.target_names),
        filled=True,
        rounded=True,
        fontsize=9,
        ax=ax,
    )
    ax.set_title("Árbol de Decisión — Dataset Iris (criterio Gini)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "arbol_iris.png", dpi=150)
    plt.close(fig)

    # --- 3. Profundidad vs Sobreajuste ---
    print("[3] Análisis de profundidad máxima (poda / overfitting)")
    profundidades = list(range(1, 11))
    tr_scores, te_scores, cv_scores = [], [], []
    for d in profundidades:
        m = DecisionTreeClassifier(max_depth=d, random_state=42)
        m.fit(X_tr, y_tr)
        tr_scores.append(float(m.score(X_tr, y_tr)))
        te_scores.append(float(m.score(X_te, y_te)))
        cv_scores.append(float(cross_val_score(m, X_tr, y_tr, cv=5).mean()))
        if d in (1, 2, 3, 5, 10):
            print(f"  max_depth={d:2d} | train={tr_scores[-1]:.3f} | test={te_scores[-1]:.3f} | CV5={cv_scores[-1]:.3f}")

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.plot(profundidades, tr_scores, "o-", label="Train accuracy")
    ax.plot(profundidades, te_scores, "s-", label="Test accuracy")
    ax.plot(profundidades, cv_scores, "^--", label="CV 5-fold (train)")
    ax.set_xlabel("Profundidad máxima (max_depth)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Efecto de max_depth en Árbol de Decisión (Iris)")
    ax.set_xticks(profundidades)
    ax.set_ylim(0.6, 1.03)
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "profundidad_vs_overfitting.png", dpi=150)
    plt.close(fig)

    # --- 4. Dataset tipo Phaser ---
    print("\n[4] Ejemplo con dataset tipo Phaser (2 características -> salto)")
    csv_phaser = DATA_DIR / "phaser_sintetico.csv"
    df_ph = generar_dataset_phaser(csv_phaser)
    Xp = df_ph[["distancia_bala", "velocidad_bala"]].to_numpy()
    yp = df_ph["salto"].to_numpy()
    Xp_tr, Xp_te, yp_tr, yp_te = train_test_split(Xp, yp, test_size=0.20, random_state=42, stratify=yp)

    clf_ph = DecisionTreeClassifier(max_depth=4, random_state=42)
    clf_ph.fit(Xp_tr, yp_tr)
    yp_pred = clf_ph.predict(Xp_te)
    acc_ph = accuracy_score(yp_te, yp_pred)
    print(f"  Dataset Phaser guardado en: {csv_phaser.name} ({len(df_ph)} filas)")
    print(f"  Accuracy Phaser (max_depth=4): {acc_ph:.4f}")
    print(classification_report(yp_te, yp_pred, target_names=["No Salto", "Salto"], digits=3))

    # Graficar fronteras de decisión 2D
    xx, yy = np.meshgrid(
        np.linspace(Xp[:, 0].min() - 15, Xp[:, 0].max() + 15, 250),
        np.linspace(Xp[:, 1].min() - 15, Xp[:, 1].max() + 15, 250),
    )
    Z = clf_ph.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.contourf(xx, yy, Z, alpha=0.28, cmap="coolwarm")
    ax.scatter(Xp_te[yp_te == 0, 0], Xp_te[yp_te == 0, 1], c="#2563eb", edgecolor="k", label="No Salto (test)")
    ax.scatter(Xp_te[yp_te == 1, 0], Xp_te[yp_te == 1, 1], c="#dc2626", edgecolor="k", label="Salto (test)")
    ax.set_title(f"Fronteras rectangulares del Árbol — Dataset Phaser (Acc={acc_ph:.1%})")
    ax.set_xlabel("Distancia de la bala (px)")
    ax.set_ylabel("Velocidad de la bala (px/s)")
    ax.legend()
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "frontera_decision_phaser.png", dpi=150)
    plt.close(fig)

    resumen = {
        "ejemplos_gini": {k: round(v, 4) for k, v in ejemplos_gini.items()},
        "primera_division_iris": {
            "regla": "petal width (cm) <= 0.8",
            "izq": c_izq.tolist(),
            "der": c_der.tolist(),
            "gini_izq": round(g_izq, 4),
            "gini_der": round(g_der, 4),
            "ganancia_gini": round(ganancia_raiz, 4),
        },
        "iris_test_accuracy": round(float(acc_iris), 4),
        "iris_confusion_matrix": cm_iris.tolist(),
        "iris_profundidad_cv5": {str(d): round(s, 4) for d, s in zip(profundidades, cv_scores)},
        "phaser": {
            "n_muestras": int(len(df_ph)),
            "test_accuracy": round(float(acc_ph), 4),
            "confusion_matrix": confusion_matrix(yp_te, yp_pred).tolist(),
        },
    }
    resumen_path = OUT_DIR / "resumen.json"
    resumen_path.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Resumen guardado en: {resumen_path}")


if __name__ == "__main__":
    main()
