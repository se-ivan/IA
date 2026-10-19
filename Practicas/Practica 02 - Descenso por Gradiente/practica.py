"""
Práctica 02 — Descenso por Gradiente: Teoría y Casos Prácticos.

Basada en https://ealcaraz85.github.io/IA.io/ (Descenso por Gradiente).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "salidas"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def descenso_parabola(w0: float, alpha: float, pasos: int = 30, centro: float = 0.0) -> list[float]:
    """Minimiza f(w) = (w - centro)^2 mediante descenso por gradiente."""
    w = float(w0)
    historial = [w]
    for _ in range(pasos):
        grad = 2.0 * (w - centro)
        w = w - alpha * grad
        historial.append(w)
    return historial


def regresion_lineal_batch(X: np.ndarray, y: np.ndarray, alpha: float, epocas: int):
    m, b = 0.0, 0.0
    n = len(y)
    hist_mse, tray = [], [(m, b)]
    for _ in range(epocas):
        y_pred = m * X + b
        error = y - y_pred
        hist_mse.append(float(np.mean(error**2)))
        grad_m = (-2.0 / n) * np.sum(X * error)
        grad_b = (-2.0 / n) * np.sum(error)
        m -= alpha * float(grad_m)
        b -= alpha * float(grad_b)
        tray.append((m, b))
    return m, b, hist_mse, tray


def regresion_lineal_minibatch(
    X: np.ndarray, y: np.ndarray, alpha: float, epocas: int, batch_size: int, seed: int = 42
):
    rng = np.random.default_rng(seed)
    m, b = 0.0, 0.0
    hist_mse = []
    for _ in range(epocas):
        idx = rng.permutation(len(X))
        for inicio in range(0, len(X), batch_size):
            lote = idx[inicio : inicio + batch_size]
            xb, yb = X[lote], y[lote]
            error = yb - (m * xb + b)
            grad_m = (-2.0 / len(xb)) * np.sum(xb * error)
            grad_b = (-2.0 / len(xb)) * np.sum(error)
            m -= alpha * float(grad_m)
            b -= alpha * float(grad_b)
        hist_mse.append(float(np.mean((y - (m * X + b)) ** 2)))
    return m, b, hist_mse


def sigmoide(z: np.ndarray | float):
    return 1.0 / (1.0 + np.exp(-z))


def regresion_logistica_gd(X: np.ndarray, y: np.ndarray, alpha: float = 0.1, epocas: int = 3000):
    m, b = 0.0, 0.0
    n = len(y)
    hist_loss = []
    for _ in range(epocas):
        p = sigmoide(m * X + b)
        p_clip = np.clip(p, 1e-12, 1 - 1e-12)
        loss = -np.mean(y * np.log(p_clip) + (1 - y) * np.log(1 - p_clip))
        hist_loss.append(float(loss))
        error = p - y
        m -= alpha * float((1.0 / n) * np.sum(X * error))
        b -= alpha * float((1.0 / n) * np.sum(error))
    return m, b, hist_loss


def main():
    print("=" * 72)
    print("PRÁCTICA 02 — DESCENSO POR GRADIENTE: TEORÍA Y CASOS PRÁCTICOS")
    print("=" * 72)

    # --- Casos 1 y 2: parábola f(w) = w^2 y sensibilidad de alpha ---
    print("\n[1] Casos 1 y 2 — f(w) = w^2 desde w0=4.0 con distintos learning rates")
    h_opt = descenso_parabola(4.0, alpha=0.1, pasos=25)
    h_lento = descenso_parabola(4.0, alpha=0.001, pasos=25)
    h_rebote = descenso_parabola(4.0, alpha=1.0, pasos=25)
    h_diverge = descenso_parabola(4.0, alpha=1.5, pasos=5)

    for i in range(5):
        print(f"  iter {i:2d} | alpha=0.1 -> w={h_opt[i]:7.4f}, f(w)={h_opt[i]**2:8.4f}")
    print(f"  Final tras 25 pasos (alpha=0.1):   w={h_opt[-1]:.6f}")
    print(f"  Final tras 25 pasos (alpha=0.001): w={h_lento[-1]:.6f} (muy lento)")
    print(f"  Final tras 25 pasos (alpha=1.0):   w={h_rebote[-1]:.6f} (rebota entre +4 y -4)")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].plot(h_rebote, "r--o", markersize=3, label="α = 1.0 (oscila)")
    axes[0].plot(h_opt, "g-o", markersize=3, label="α = 0.1 (equilibrado)")
    axes[0].plot(h_lento, "b-", lw=2, label="α = 0.001 (muy lento)")
    axes[0].axhline(0, color="gray", ls=":", alpha=0.6)
    axes[0].set_title("Caso 2: Mismo problema f(w)=w², distinto α")
    axes[0].set_xlabel("Iteración")
    axes[0].set_ylabel("w")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(range(len(h_diverge)), h_diverge, "m-s", lw=2, label="α = 1.5 (diverge)")
    axes[1].axhline(0, color="gray", ls=":", alpha=0.6)
    axes[1].set_title("Ejercicio B: Divergencia con α = 1.5 (5 pasos)")
    axes[1].set_xlabel("Iteración")
    axes[1].set_ylabel("w")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "learning_rates.png", dpi=150)
    plt.close(fig)

    # --- Caso 3 y 5: Regresión lineal (pizzas) Batch vs SGD vs Mini-batch vs OLS ---
    print("\n[2] Casos 3 y 5 — Regresión lineal (precio de pizzas según tamaño)")
    X_pizza = np.array([6, 8, 10, 12, 14], dtype=float)
    y_pizza = np.array([7, 9, 13, 15, 17], dtype=float)

    m_batch, b_batch, mse_batch, tray_batch = regresion_lineal_batch(
        X_pizza, y_pizza, alpha=0.005, epocas=4000
    )
    m_mb, b_mb, mse_mb = regresion_lineal_minibatch(
        X_pizza, y_pizza, alpha=0.002, epocas=1500, batch_size=2, seed=42
    )
    m_sgd, b_sgd, mse_sgd = regresion_lineal_minibatch(
        X_pizza, y_pizza, alpha=0.001, epocas=1500, batch_size=1, seed=42
    )

    ols = LinearRegression().fit(X_pizza.reshape(-1, 1), y_pizza)
    m_ols, b_ols = float(ols.coef_[0]), float(ols.intercept_)

    print(f"  Batch GD:      m={m_batch:.4f}, b={b_batch:.4f}, MSE={mse_batch[-1]:.4f}")
    print(f"  Mini-batch GD: m={m_mb:.4f}, b={b_mb:.4f}, MSE={mse_mb[-1]:.4f}")
    print(f"  SGD (bs=1):    m={m_sgd:.4f}, b={b_sgd:.4f}, MSE={mse_sgd[-1]:.4f}")
    print(f"  Exacto OLS:    m={m_ols:.4f}, b={b_ols:.4f}")
    print(f"  Predicción pizza 11\": Batch=${m_batch*11 + b_batch:.2f} | OLS=${m_ols*11 + b_ols:.2f}")

    # Gráfica superficie MSE + recta ajustada + curva de error
    ms = np.linspace(-0.2, 2.2, 100)
    bs = np.linspace(-3.0, 3.0, 100)
    MM, BB = np.meshgrid(ms, bs)
    ZZ = np.mean((y_pizza[:, None, None] - (MM[None] * X_pizza[:, None, None] + BB[None])) ** 2, axis=0)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    cs = axes[0].contourf(MM, BB, ZZ, levels=25, cmap="viridis")
    plt.colorbar(cs, ax=axes[0], label="MSE")
    tx, ty = zip(*tray_batch[::20])
    axes[0].plot(tx, ty, "w-", lw=1.6, label="Trayectoria Batch GD")
    axes[0].plot(m_ols, b_ols, "r*", markersize=12, label="Mínimo OLS")
    axes[0].set_title("Superficie MSE en (m, b)")
    axes[0].set_xlabel("Pendiente m")
    axes[0].set_ylabel("Intercepto b")
    axes[0].legend(fontsize=8)

    axes[1].plot(mse_batch[:300], label="Batch GD")
    axes[1].plot(mse_mb[:300], label="Mini-batch (bs=2)", alpha=0.85)
    axes[1].plot(mse_sgd[:300], label="SGD (bs=1)", alpha=0.75)
    axes[1].set_title("Descenso del MSE (primeras 300 épocas)")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("MSE")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    x_line = np.linspace(5, 15, 100)
    axes[2].scatter(X_pizza, y_pizza, color="#1d4ed8", s=55, zorder=3, label="Datos pizzas")
    axes[2].plot(x_line, m_batch * x_line + b_batch, "g-", lw=2, label=f"Batch GD: {m_batch:.2f}x + {b_batch:.2f}")
    axes[2].plot(x_line, m_ols * x_line + b_ols, "r--", lw=1.5, label=f"OLS: {m_ols:.2f}x + {b_ols:.2f}")
    axes[2].set_title("Ajuste de recta — Precio de pizzas")
    axes[2].set_xlabel("Tamaño (pulgadas)")
    axes[2].set_ylabel("Precio ($)")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "superficie_mse_y_recta.png", dpi=150)
    plt.close(fig)

    # --- Caso 4: Regresión logística con sigmoide ---
    print("\n[3] Caso 4 — Regresión logística (horas de estudio vs aprobar)")
    X_horas = np.array([1, 2, 3, 4, 5, 6], dtype=float)
    y_aprob = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    m_log, b_log, loss_log = regresion_logistica_gd(X_horas, y_aprob, alpha=0.1, epocas=3000)
    probs_ej = {str(h): float(sigmoide(m_log * h + b_log)) for h in (2.5, 3.5, 4.5)}
    print(f"  m={m_log:.4f}, b={b_log:.4f}, log-loss final={loss_log[-1]:.4f}")
    for h, pr in probs_ej.items():
        print(f"  {h}h -> P(aprobó) = {pr:.1%}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    xs = np.linspace(0.5, 6.5, 200)
    axes[0].scatter(X_horas, y_aprob, color="#1d4ed8", s=65, zorder=3, label="Datos reales")
    axes[0].plot(xs, sigmoide(m_log * xs + b_log), "r-", lw=2.2, label="Sigmoide aprendida")
    axes[0].axhline(0.5, color="gray", ls="--", alpha=0.6, label="Umbral 0.5")
    axes[0].set_title("Caso 4: Regresión logística desde cero")
    axes[0].set_xlabel("Horas de estudio")
    axes[0].set_ylabel("P(aprobar)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(loss_log, color="#0f766e", lw=2)
    axes[1].set_title("Entropía cruzada binaria (log-loss)")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "regresion_logistica_sigmoide.png", dpi=150)
    plt.close(fig)

    # --- Ejercicios guiados A, B y C ---
    print("\n[4] Ejercicios guiados A, B y C del apunte")
    ej_a = descenso_parabola(w0=0.0, alpha=0.1, pasos=40, centro=3.0)
    print(f"  Ejercicio A — f(w)=(w-3)^2, w0=0, α=0.1: primeros pasos={[round(x, 4) for x in ej_a[:5]]}, final={ej_a[-1]:.5f}")
    print(f"  Ejercicio B — f(w)=w^2, w0=4, α=1.5:     pasos 0..5={[round(x, 2) for x in h_diverge]} (diverge)")

    X_c = np.array([1.0, 2.0, 3.0])
    y_c = np.array([2.0, 4.0, 6.0])
    m_c, b_c, mse_c, _ = regresion_lineal_batch(X_c, y_c, alpha=0.05, epocas=2000)
    print(f"  Ejercicio C — y=2x:                      m={m_c:.4f}, b={b_c:.4f}, MSE={mse_c[-1]:.6e}")

    assert abs(ej_a[1] - 0.6) < 1e-6 and abs(ej_a[2] - 1.08) < 1e-6 and abs(ej_a[-1] - 3.0) < 1e-3
    assert abs(h_diverge[-1]) > abs(h_diverge[0]) * 10
    assert abs(m_c - 2.0) < 1e-3 and abs(b_c) < 1e-3

    resumen = {
        "parabola_w2": {
            "w_final_alpha_0_1": round(h_opt[-1], 6),
            "w_final_alpha_0_001": round(h_lento[-1], 6),
            "w_final_alpha_1_0": round(h_rebote[-1], 6),
        },
        "regresion_lineal_pizzas": {
            "batch_gd": {"m": round(m_batch, 4), "b": round(b_batch, 4), "mse": round(mse_batch[-1], 4)},
            "minibatch_gd": {"m": round(m_mb, 4), "b": round(b_mb, 4), "mse": round(mse_mb[-1], 4)},
            "sgd": {"m": round(m_sgd, 4), "b": round(b_sgd, 4), "mse": round(mse_sgd[-1], 4)},
            "ols_exacto": {"m": round(m_ols, 4), "b": round(b_ols, 4)},
            "prediccion_pizza_11": round(m_batch * 11 + b_batch, 2),
        },
        "regresion_logistica_horas": {
            "m": round(m_log, 4),
            "b": round(b_log, 4),
            "log_loss_final": round(loss_log[-1], 4),
            "probabilidades_ejemplo": {k: round(v, 4) for k, v in probs_ej.items()},
        },
        "ejercicios_guiados": {
            "ejercicio_A_primeros_4": [round(x, 4) for x in ej_a[:4]],
            "ejercicio_A_final": round(ej_a[-1], 5),
            "ejercicio_B_diverge_5_pasos": [round(x, 2) for x in h_diverge],
            "ejercicio_C_recta_2x": {"m": round(m_c, 4), "b": round(b_c, 4), "mse": mse_c[-1]},
        },
    }
    resumen_path = OUT_DIR / "resumen.json"
    resumen_path.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResumen guardado en: {resumen_path}")


if __name__ == "__main__":
    main()
