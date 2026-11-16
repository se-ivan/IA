"""
Práctica 06 — Métricas de Evaluación para Machine Learning.

Basada en https://ealcaraz85.github.io/IA.io/ (Métricas de Evaluación para Machine Learning).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "salidas"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def metricas_desde_matriz(tn: int, fp: int, fn: int, tp: int) -> dict[str, float]:
    total = tn + fp + fn + tp
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom else 0.0
    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "especificidad": spec,
        "mcc": mcc,
    }


def main():
    print("=" * 72)
    print("PRÁCTICA 06 — MÉTRICAS DE EVALUACIÓN PARA MACHINE LEARNING")
    print("=" * 72)

    # --- 1. Verificación manual vs scikit-learn ---
    print("\n[1] Cálculo manual vs scikit-learn (ejemplo de 10 muestras del apunte)")
    y_real = [0, 0, 0, 1, 1, 1, 0, 1, 0, 1]
    y_pred = [0, 0, 1, 1, 1, 0, 0, 1, 0, 1]
    tn, fp, fn, tp = confusion_matrix(y_real, y_pred).ravel()
    m_man = metricas_desde_matriz(int(tn), int(fp), int(fn), int(tp))
    assert abs(m_man["accuracy"] - accuracy_score(y_real, y_pred)) < 1e-9
    assert abs(m_man["precision"] - precision_score(y_real, y_pred)) < 1e-9
    assert abs(m_man["recall"] - recall_score(y_real, y_pred)) < 1e-9
    assert abs(m_man["f1"] - f1_score(y_real, y_pred)) < 1e-9
    assert abs(m_man["mcc"] - matthews_corrcoef(y_real, y_pred)) < 1e-9
    print(
        f"  TN={tn}, FP={fp}, FN={fn}, TP={tp} | "
        f"Acc={m_man['accuracy']:.2f}, Prec={m_man['precision']:.2f}, Rec={m_man['recall']:.2f}, "
        f"F1={m_man['f1']:.2f}, MCC={m_man['mcc']:.2f} (100% coincide con sklearn)"
    )

    # --- 2. Escenarios del juego + Ejercicio 1 ---
    print("\n[2] Escenarios del juego de salto y Ejercicio 1 del apunte")
    escenarios = {
        "Ejemplo base (apunte)": (70, 10, 5, 15),
        "Escenario 1: Conservador": (75, 5, 15, 5),
        "Escenario 2: Agresivo": (50, 30, 2, 18),
        "Escenario 3: Balanceado": (70, 10, 3, 17),
        "Ejercicio 1 (apunte)": (60, 20, 10, 10),
    }
    res_esc = {}
    for nombre, (tn_e, fp_e, fn_e, tp_e) in escenarios.items():
        r = metricas_desde_matriz(tn_e, fp_e, fn_e, tp_e)
        res_esc[nombre] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
        print(
            f"  {nombre:26s} | Acc={r['accuracy']:.1%} | Prec={r['precision']:.1%} | "
            f"Rec={r['recall']:.1%} | F1={r['f1']:.1%} | Spec={r['especificidad']:.1%} | MCC={r['mcc']:+.3f}"
        )

    # Verificar exactamente los valores esperados del Ejercicio 1
    ej1 = res_esc["Ejercicio 1 (apunte)"]
    assert ej1["accuracy"] == 0.7 and ej1["recall"] == 0.5 and abs(ej1["f1"] - 0.4) < 1e-4

    # Gráfica 1: Matrices de confusión y comparativa de los 3 escenarios del juego
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.9))
    claves_juego = ["Escenario 1: Conservador", "Escenario 2: Agresivo", "Escenario 3: Balanceado"]
    for idx, nombre in enumerate(claves_juego):
        tn_e, fp_e, fn_e, tp_e = escenarios[nombre]
        mat = np.array([[tn_e, fp_e], [fn_e, tp_e]])
        axes[idx].imshow(mat, cmap="Blues", vmin=0, vmax=80)
        for i in range(2):
            for j in range(2):
                txt_col = "white" if mat[i, j] > 45 else "black"
                axes[idx].text(j, i, str(mat[i, j]), ha="center", va="center", fontsize=13, fontweight="bold", color=txt_col)
        axes[idx].set_xticks([0, 1])
        axes[idx].set_xticklabels(["No Salto", "Salto"])
        axes[idx].set_yticks([0, 1])
        axes[idx].set_yticklabels(["No Salto", "Salto"])
        axes[idx].set_xlabel("Predicción")
        if idx == 0:
            axes[idx].set_ylabel("Real")
        axes[idx].set_title(nombre.replace("Escenario ", "Esc. "), fontsize=10)

    metric_names = ["accuracy", "precision", "recall", "f1"]
    x_m = np.arange(len(metric_names))
    w = 0.25
    for i, nombre in enumerate(claves_juego):
        vals = [res_esc[nombre][m] for m in metric_names]
        axes[3].bar(x_m + (i - 1) * w, vals, w, label=nombre.split(": ")[1])
    axes[3].set_xticks(x_m)
    axes[3].set_xticklabels(["Acc", "Prec", "Recall", "F1"])
    axes[3].set_ylim(0, 1.05)
    axes[3].set_title("Comparativa de escenarios")
    axes[3].legend(fontsize=8)
    axes[3].grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "escenarios_y_matrices.png", dpi=150)
    plt.close(fig)

    # --- 3. Clases desbalanceadas (90/10): Trivial vs MLP + ROC, PR y Ejercicio 3 ---
    print("\n[3] Clases desbalanceadas (90% No Salto / 10% Salto): Trivial vs MLP")
    X, y = make_classification(
        n_samples=1200,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        weights=[0.90, 0.10],
        flip_y=0.02,
        class_sep=1.2,
        random_state=42,
    )
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)

    # Clasificador trivial (siempre predice 0)
    pred_trivial = np.zeros_like(y_te)
    tn_t, fp_t, fn_t, tp_t = confusion_matrix(y_te, pred_trivial).ravel()
    m_triv = metricas_desde_matriz(int(tn_t), int(fp_t), int(fn_t), int(tp_t))
    print(
        f"  Modelo trivial (siempre 0): Acc={m_triv['accuracy']:.1%}, "
        f"Recall={m_triv['recall']:.1%}, F1={m_triv['f1']:.1%}, MCC={m_triv['mcc']:.3f}  <-- ¡Trampa de accuracy!"
    )

    mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=400, random_state=42),
    )
    mlp.fit(X_tr, y_tr)
    y_proba = mlp.predict_proba(X_te)[:, 1]

    # Ejercicio 3: comparar umbral 0.5 vs umbral 0.3 para subir Recall
    umbrales_mlp = {}
    for u in (0.5, 0.3, 0.2):
        yp = (y_proba >= u).astype(int)
        tn_m, fp_m, fn_m, tp_m = confusion_matrix(y_te, yp).ravel()
        mm = metricas_desde_matriz(int(tn_m), int(fp_m), int(fn_m), int(tp_m))
        umbrales_mlp[str(u)] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in mm.items()}
        print(
            f"  MLP (umbral={u:.1f}):         Acc={mm['accuracy']:.1%}, "
            f"Prec={mm['precision']:.1%}, Recall={mm['recall']:.1%}, F1={mm['f1']:.1%}, MCC={mm['mcc']:.3f}"
        )

    fpr, tpr, _ = roc_curve(y_te, y_proba)
    roc_auc = float(roc_auc_score(y_te, y_proba))
    prec_v, rec_v, _ = precision_recall_curve(y_te, y_proba)
    pr_auc = float(auc(rec_v, prec_v))
    print(f"  MLP ROC-AUC = {roc_auc:.3f} | PR-AUC = {pr_auc:.3f}")

    # Gráfica 2: Curva ROC, Curva Precision-Recall y Barrido de Umbral
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes[0].plot(fpr, tpr, color="#1d4ed8", lw=2.2, label=f"MLP (AUC = {roc_auc:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1.2, label="Aleatorio (0.50)")
    axes[0].set_title("Curva ROC")
    axes[0].set_xlabel("False Positive Rate (FPR)")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(rec_v, prec_v, color="#0f766e", lw=2.2, label=f"MLP (PR-AUC = {pr_auc:.3f})")
    axes[1].axhline(float(y_te.mean()), color="gray", ls="--", label=f"Baseline ({y_te.mean():.2f})")
    axes[1].set_title("Curva Precision-Recall (clases 90/10)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    grid_u = np.linspace(0.05, 0.90, 35)
    l_prec = [precision_score(y_te, (y_proba >= u).astype(int), zero_division=0) for u in grid_u]
    l_rec = [recall_score(y_te, (y_proba >= u).astype(int), zero_division=0) for u in grid_u]
    l_f1 = [f1_score(y_te, (y_proba >= u).astype(int), zero_division=0) for u in grid_u]
    axes[2].plot(grid_u, l_prec, label="Precision", lw=2)
    axes[2].plot(grid_u, l_rec, label="Recall", lw=2)
    axes[2].plot(grid_u, l_f1, label="F1-Score", lw=2)
    axes[2].axvline(0.5, color="gray", ls=":", label="Umbral 0.5")
    axes[2].axvline(0.3, color="#dc2626", ls="--", label="Umbral 0.3 (Ej.3)")
    axes[2].set_title("Ejercicio 3: Mejorar Recall bajando umbral")
    axes[2].set_xlabel("Umbral")
    axes[2].set_ylabel("Valor")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "curvas_roc_pr_y_umbral.png", dpi=150)
    plt.close(fig)

    resumen = {
        "verificacion_manual_vs_sklearn_ok": True,
        "escenarios_y_ejercicio_1": res_esc,
        "desbalanceado_90_10": {
            "modelo_trivial": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m_triv.items()},
            "mlp_roc_auc": round(roc_auc, 4),
            "mlp_pr_auc": round(pr_auc, 4),
            "mlp_por_umbral": umbrales_mlp,
        },
    }
    resumen_path = OUT_DIR / "resumen.json"
    resumen_path.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResumen guardado en: {resumen_path}")


if __name__ == "__main__":
    main()
