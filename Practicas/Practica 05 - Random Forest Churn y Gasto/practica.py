"""
Práctica 05 — Random Forest: Abandono (Churn), Regresión de Gasto y Ejercicios.

Basada en https://ealcaraz85.github.io/IA.io/ (Random Forest — Secciones 8, 9 y 13).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "salidas"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def generar_datos_churn(n: int = 1000, seed: int = 21) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    meses = rng.integers(1, 48, n)
    horas = rng.gamma(2.0, 8.0, n)
    tickets = rng.poisson(1.5, n)
    precio = rng.choice([99, 149, 199], n, p=[0.4, 0.4, 0.2])
    app = rng.integers(0, 2, n)

    # Desplazamiento (-0.9) para generar un desbalance realista (~25-30% churn)
    logit = (
        -0.9
        - 0.04 * meses
        - 0.03 * horas
        + 0.45 * tickets
        + 0.004 * precio
        - 0.45 * app
        + rng.normal(0, 0.7, n)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.random(n) < prob).astype(int)

    return pd.DataFrame(
        {
            "meses_antiguedad": meses,
            "horas_mes": np.round(horas, 2),
            "tickets_soporte": tickets,
            "precio_plan": precio,
            "usa_app": app,
            "churn": churn,
        }
    )


def main():
    print("=" * 72)
    print("PRÁCTICA 05 — RANDOM FOREST: CHURN, REGRESIÓN Y EXPERIMENTOS")
    print("=" * 72)

    df = generar_datos_churn(n=1000, seed=21)
    X = df.drop(columns=["churn"])
    y = df["churn"]
    tasa_churn = float(y.mean())
    print(f"\nDataset generado: {len(df)} clientes | Tasa de abandono (churn=1): {tasa_churn:.1%}")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    # --- 1. Modelo base de clasificación (Sección 8) ---
    print("\n[1] Clasificación de abandono (RandomForestClassifier con OOB)")
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        oob_score=True,
    )
    rf.fit(X_tr, y_tr)
    y_hat = rf.predict(X_te)
    y_proba = rf.predict_proba(X_te)[:, 1]

    cm = confusion_matrix(y_te, y_hat)
    auc_base = float(roc_auc_score(y_te, y_proba))
    oob_base = float(rf.oob_score_)
    print("  Matriz de confusión:\n", cm)
    print(classification_report(y_te, y_hat, target_names=["Permanece", "Abandona"], digits=3))
    print(f"  ROC-AUC: {auc_base:.3f} | Puntuación OOB: {oob_base:.3f}")

    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\n  Importancia de variables:")
    for col, val in imp.items():
        print(f"    {col:18s}: {val:.3f}")

    # --- 2. Calibración de umbral de decisión ---
    print("\n[2] Calibración del umbral de decisión (0.3, 0.5, 0.7)")
    umbrales_res = {}
    for u in (0.3, 0.5, 0.7):
        pred_u = (y_proba >= u).astype(int)
        p_u = float(precision_score(y_te, pred_u, zero_division=0))
        r_u = float(recall_score(y_te, pred_u, zero_division=0))
        f1_u = float(f1_score(y_te, pred_u, zero_division=0))
        umbrales_res[str(u)] = {"precision": round(p_u, 3), "recall": round(r_u, 3), "f1": round(f1_u, 3)}
        print(f"  umbral={u:.1f} -> Precision={p_u:.3f} | Recall={r_u:.3f} | F1={f1_u:.3f}")

    # --- 3. Variante de regresión: estimación de gasto (Sección 9) ---
    print("\n[3] Variante de regresión: estimación de gasto mensual (RandomForestRegressor)")
    rng = np.random.default_rng(21)
    gasto = (
        20
        + 0.8 * df["horas_mes"]
        + 0.15 * df["precio_plan"]
        - 2.0 * df["usa_app"]
        + rng.normal(0, 8, len(df))
    )
    y_reg = np.clip(gasto, 5, None)
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(X, y_reg, test_size=0.25, random_state=0)
    rfr = RandomForestRegressor(
        n_estimators=250, max_depth=10, min_samples_leaf=4, random_state=0, n_jobs=-1
    )
    rfr.fit(Xr_tr, yr_tr)
    pred_reg = rfr.predict(Xr_te)
    mae_reg = float(mean_absolute_error(yr_te, pred_reg))
    r2_reg = float(r2_score(yr_te, pred_reg))
    print(f"  MAE = ${mae_reg:.2f} | R² = {r2_reg:.3f}")

    # --- 4. Ejercicios de la Sección 13 ---
    print("\n[4] Ejercicios de la Sección 13")

    # Ejercicio 1: n_estimators = 10 vs 400 (ROC-AUC y tiempo)
    ej1 = {}
    for n_est in (10, 400):
        t0 = time.perf_counter()
        m = RandomForestClassifier(
            n_estimators=n_est, max_depth=10, min_samples_leaf=5, class_weight="balanced", random_state=42, n_jobs=-1
        )
        m.fit(X_tr, y_tr)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        auc = float(roc_auc_score(y_te, m.predict_proba(X_te)[:, 1]))
        ej1[str(n_est)] = {"roc_auc": round(auc, 4), "tiempo_ms": round(dt_ms, 1)}
        print(f"  Ej.1 n_estimators={n_est:3d} -> ROC-AUC={auc:.4f} | tiempo={dt_ms:.1f} ms")

    # Ejercicio 2: max_depth = 3 vs 30 (train vs test accuracy)
    ej2 = {}
    for depth in (3, 30):
        m = RandomForestClassifier(
            n_estimators=200, max_depth=depth, min_samples_leaf=1, class_weight="balanced", random_state=42, n_jobs=-1
        )
        m.fit(X_tr, y_tr)
        acc_tr = float(accuracy_score(y_tr, m.predict(X_tr)))
        acc_te = float(accuracy_score(y_te, m.predict(X_te)))
        ej2[str(depth)] = {
            "train_accuracy": round(acc_tr, 4),
            "test_accuracy": round(acc_te, 4),
            "brecha": round(acc_tr - acc_te, 4),
        }
        print(
            f"  Ej.2 max_depth={depth:2d} -> Train Acc={acc_tr:.3f} | Test Acc={acc_te:.3f} "
            f"| Brecha={acc_tr - acc_te:+.3f}"
        )

    # Ejercicio 3: efecto de omitir class_weight="balanced" sobre Recall de clase positiva
    ej3 = {}
    for cw_label, cw_val in [("sin_balanced", None), ("con_balanced", "balanced")]:
        m = RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=5, class_weight=cw_val, random_state=42, n_jobs=-1
        )
        m.fit(X_tr, y_tr)
        yp = m.predict(X_te)
        ej3[cw_label] = {
            "precision_pos": round(float(precision_score(y_te, yp)), 4),
            "recall_pos": round(float(recall_score(y_te, yp)), 4),
            "f1_pos": round(float(f1_score(y_te, yp)), 4),
        }
        print(
            f"  Ej.3 {cw_label:12s} -> Precision={ej3[cw_label]['precision_pos']:.3f} | "
            f"Recall={ej3[cw_label]['recall_pos']:.3f} | F1={ej3[cw_label]['f1_pos']:.3f}"
        )

    # --- Gráfica 1: Importancia de variables y calibración de umbral ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    imp_ord = imp.sort_values(ascending=True)
    axes[0].barh(imp_ord.index, imp_ord.values, color="#2563eb")
    axes[0].set_title("Importancia de variables (Random Forest Churn)")
    axes[0].set_xlabel("Reducción media de impureza")
    axes[0].grid(True, axis="x", alpha=0.3)

    u_grid = np.linspace(0.15, 0.85, 29)
    ps = [precision_score(y_te, (y_proba >= u).astype(int), zero_division=0) for u in u_grid]
    rs = [recall_score(y_te, (y_proba >= u).astype(int), zero_division=0) for u in u_grid]
    fs = [f1_score(y_te, (y_proba >= u).astype(int), zero_division=0) for u in u_grid]
    axes[1].plot(u_grid, ps, "b-o", markersize=3, label="Precision")
    axes[1].plot(u_grid, rs, "r-s", markersize=3, label="Recall")
    axes[1].plot(u_grid, fs, "g-^", markersize=3, label="F1-Score")
    axes[1].axvline(0.5, color="gray", ls="--", alpha=0.6)
    axes[1].set_title("Compromiso Precision vs Recall por umbral")
    axes[1].set_xlabel("Umbral de decisión")
    axes[1].set_ylabel("Métrica")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "importancias_y_umbrales.png", dpi=150)
    plt.close(fig)

    # --- Gráfica 2: Ejercicios Sección 13 + Regresión ---
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    # Ej 2: max_depth 3 vs 30
    x2 = np.arange(2)
    axes[0].bar(x2 - 0.18, [ej2["3"]["train_accuracy"], ej2["30"]["train_accuracy"]], 0.34, label="Train")
    axes[0].bar(x2 + 0.18, [ej2["3"]["test_accuracy"], ej2["30"]["test_accuracy"]], 0.34, label="Test")
    axes[0].set_xticks(x2)
    axes[0].set_xticklabels(["max_depth=3", "max_depth=30"])
    axes[0].set_ylim(0.5, 1.08)
    axes[0].set_title("Ej. 2: Sobreajuste según profundidad")
    axes[0].legend()
    axes[0].grid(True, axis="y", alpha=0.3)

    # Ej 3: class_weight
    x3 = np.arange(2)
    axes[1].bar(
        x3 - 0.18,
        [ej3["sin_balanced"]["recall_pos"], ej3["con_balanced"]["recall_pos"]],
        0.34,
        label="Recall (churn=1)",
        color="#ef4444",
    )
    axes[1].bar(
        x3 + 0.18,
        [ej3["sin_balanced"]["f1_pos"], ej3["con_balanced"]["f1_pos"]],
        0.34,
        label="F1 (churn=1)",
        color="#10b981",
    )
    axes[1].set_xticks(x3)
    axes[1].set_xticklabels(["Sin balanced", "Con balanced"])
    axes[1].set_ylim(0, 1.0)
    axes[1].set_title("Ej. 3: Efecto de class_weight='balanced'")
    axes[1].legend()
    axes[1].grid(True, axis="y", alpha=0.3)

    # Regresión: Real vs Predicho
    axes[2].scatter(yr_te, pred_reg, alpha=0.55, s=22, color="#7c3aed")
    lims = [min(yr_te.min(), pred_reg.min()), max(yr_te.max(), pred_reg.max())]
    axes[2].plot(lims, lims, "k--", lw=1.4, label="Ideal y=x")
    axes[2].set_title(f"Regresión de gasto (MAE=${mae_reg:.1f}, R²={r2_reg:.2f})")
    axes[2].set_xlabel("Gasto real ($)")
    axes[2].set_ylabel("Gasto predicho ($)")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "ejercicios_random_forest.png", dpi=150)
    plt.close(fig)

    resumen = {
        "tasa_churn": round(tasa_churn, 4),
        "modelo_base": {
            "roc_auc": round(auc_base, 4),
            "oob_score": round(oob_base, 4),
            "confusion_matrix": cm.tolist(),
            "importancias": {k: round(float(v), 4) for k, v in imp.items()},
        },
        "umbrales": umbrales_res,
        "regresion_gasto": {"mae": round(mae_reg, 3), "r2": round(r2_reg, 4)},
        "ejercicios_seccion_13": {
            "ejercicio_1_n_estimators": ej1,
            "ejercicio_2_max_depth": ej2,
            "ejercicio_3_class_weight": ej3,
        },
    }
    resumen_path = OUT_DIR / "resumen.json"
    resumen_path.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResumen guardado en: {resumen_path}")


if __name__ == "__main__":
    main()
