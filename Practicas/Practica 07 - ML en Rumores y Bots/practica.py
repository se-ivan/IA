"""
Práctica 07 — Cómo usar ML clásico en rumores y bots (Caso práctico completo).

Basada en https://ealcaraz85.github.io/IA.io/ (Cómo usar ML clásico en rumores y bots).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "salidas"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 72)
    print("PRÁCTICA 07 — ML CLÁSICO EN RUMORES Y BOTS (PIPELINE DE 4 MODELOS)")
    print("=" * 72)

    # --- 1. Similitud coseno: detectar mismo rumor o copia ---
    print("\n[1] Similitud coseno — Detectar copias y agrupar el hilo del rumor")
    vocab = ["examen", "filtro", "pdf", "rumor", "cafeteria", "menu"]
    publicaciones = [
        {"id": "T1", "usuario": "@ana", "minuto": 0, "vec": [1, 1, 1, 1, 0, 0]},
        {"id": "T2", "usuario": "@bruno", "minuto": 4, "vec": [2, 1, 1, 1, 0, 0]},
        {"id": "T3", "usuario": "@carla", "minuto": 6, "vec": [0, 0, 0, 0, 2, 1]},
        {"id": "T4", "usuario": "@botx07", "minuto": 5, "vec": [1, 1, 1, 1, 0, 0]},
    ]
    X_txt = np.array([p["vec"] for p in publicaciones], dtype=float)
    sim_mat = cosine_similarity(X_txt)
    etiquetas_t = [f"{p['id']} ({p['usuario']})" for p in publicaciones]

    print(f"  Vocabulario: {vocab}")
    print("  Matriz de similitud coseno:")
    print(pd.DataFrame(np.round(sim_mat, 3), index=etiquetas_t, columns=[p["id"] for p in publicaciones]))
    assert abs(sim_mat[0, 3] - 1.0) < 1e-9
    assert abs(sim_mat[0, 1] - (5.0 / (2.0 * np.sqrt(7.0)))) < 1e-6
    assert abs(sim_mat[0, 2] - 0.0) < 1e-9

    # Coseno + timeline -> identificar origen del hilo
    hilo_rumor = [p for idx, p in enumerate(publicaciones) if sim_mat[0, idx] >= 0.85]
    origen = min(hilo_rumor, key=lambda p: p["minuto"])
    print(
        f"  -> Hilo del rumor (cos>=0.85): {[p['usuario'] for p in hilo_rumor]} | "
        f"Origen por timeline: {origen['usuario']} (min {origen['minuto']})"
    )

    # --- 2. k-NN: clasificar cuentas como bot o humano ---
    print("\n[2] k-NN — Clasificar cuentas como bot o humano")
    cuentas_hist = pd.DataFrame(
        [
            {"cuenta": "H1", "tweets_hora": 2.0, "pct_rt": 0.20, "dias_cuenta": 10.0, "etiqueta": "humano"},
            {"cuenta": "H2", "tweets_hora": 3.0, "pct_rt": 0.30, "dias_cuenta": 12.0, "etiqueta": "humano"},
            {"cuenta": "B1", "tweets_hora": 40.0, "pct_rt": 0.90, "dias_cuenta": 1.0, "etiqueta": "bot"},
            {"cuenta": "B2", "tweets_hora": 35.0, "pct_rt": 0.85, "dias_cuenta": 2.0, "etiqueta": "bot"},
        ]
    )
    X_knn = cuentas_hist[["tweets_hora", "pct_rt", "dias_cuenta"]].to_numpy()
    y_knn = cuentas_hist["etiqueta"].to_numpy()
    N_sosp = np.array([[38.0, 0.88, 1.5]])

    dists = np.sqrt(np.sum((X_knn - N_sosp) ** 2, axis=1))
    for cuenta, etq, d in sorted(zip(cuentas_hist["cuenta"], y_knn, dists), key=lambda t: t[2]):
        print(f"  Distancia a {cuenta} ({etq:6s}): d = {d:.2f}")

    knn_raw = KNeighborsClassifier(n_neighbors=3).fit(X_knn, y_knn)
    knn_scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3)).fit(X_knn, y_knn)
    pred_raw = str(knn_raw.predict(N_sosp)[0])
    pred_scaled = str(knn_scaled.predict(N_sosp)[0])
    print(f"  Predicción N=(38, 0.88, 1.5) -> sin escalar: {pred_raw} | con StandardScaler: {pred_scaled}")
    assert pred_raw == "bot" and pred_scaled == "bot"

    # --- 3. Árbol de decisión: protocolo de acción ---
    print("\n[3] Árbol de decisión — Protocolo de verificación ante una cuenta")
    df_proto = pd.DataFrame(
        [
            [1, 1, 0, "amplifica_masa"],
            [1, 1, 0, "amplifica_masa"],
            [1, 0, 1, "amplifica_inf"],
            [1, 0, 1, "amplifica_inf"],
            [0, 0, 1, "ignora"],
            [0, 0, 0, "ignora"],
            [1, 0, 0, "amplifica_leve"],
            [0, 1, 0, "ignora"],
        ],
        columns=["coseno_alto", "es_bot", "muchos_seguidores", "accion"],
    )
    X_arb = df_proto[["coseno_alto", "es_bot", "muchos_seguidores"]]
    y_arb = df_proto["accion"]
    arbol = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X_arb, y_arb)
    reglas_txt = export_text(arbol, feature_names=list(X_arb.columns))
    print(reglas_txt)

    caso_nuevo = pd.DataFrame([[1, 0, 1]], columns=X_arb.columns)
    accion_nueva = str(arbol.predict(caso_nuevo)[0])
    print(f"  Caso nuevo (coseno_alto=1, es_bot=0, muchos_seguidores=1) -> {accion_nueva}")
    assert accion_nueva == "amplifica_inf"

    # --- 4. Regresión lineal múltiple: estimar alcance del rumor ---
    print("\n[4] Regresión lineal múltiple — Estimar alcance según minutos y bots")
    X_reg = np.array([[10, 0], [10, 5], [30, 0], [30, 5], [50, 0], [50, 5]], dtype=float)
    y_reg = np.array([40, 110, 75, 150, 110, 190], dtype=float)
    reg = LinearRegression().fit(X_reg, y_reg)
    b0 = float(reg.intercept_)
    b_min, b_bots = float(reg.coef_[0]), float(reg.coef_[1])
    alcance_60_0 = float(reg.predict([[60, 0]])[0])
    alcance_60_5 = float(reg.predict([[60, 5]])[0])
    alcance_60_10 = float(reg.predict([[60, 10]])[0])
    print(f"  Modelo: alcance ≈ {b0:.2f} + {b_min:.2f}·minutos + {b_bots:.2f}·bots")
    print(f"  Proyección @60 min: 0 bots ≈ {alcance_60_0:.1f} | 5 bots ≈ {alcance_60_5:.1f} | 10 bots ≈ {alcance_60_10:.1f}")

    # --- 5. Pipeline encadenado en un lote de cuentas nuevas ---
    print("\n[5] Pipeline completo encadenado (Coseno -> k-NN -> Árbol -> Regresión)")
    entrantes = [
        {"cuenta": "@bot_clon_99", "vec": [1, 1, 1, 1, 0, 0], "tweets_hora": 42, "pct_rt": 0.92, "dias": 1, "seguidores": 120},
        {"cuenta": "@lider_campus", "vec": [2, 1, 1, 1, 0, 0], "tweets_hora": 4, "pct_rt": 0.25, "dias": 18, "seguidores": 8500},
        {"cuenta": "@alumno_cafe", "vec": [0, 0, 0, 0, 1, 1], "tweets_hora": 2, "pct_rt": 0.15, "dias": 14, "seguidores": 300},
        {"cuenta": "@alumno_duda", "vec": [1, 1, 0, 1, 0, 0], "tweets_hora": 3, "pct_rt": 0.30, "dias": 9, "seguidores": 240},
    ]
    vec_ref = X_txt[0:1]
    decisiones_pipeline = []
    bots_detectados = 0
    for item in entrantes:
        cos_v = float(cosine_similarity([item["vec"]], vec_ref)[0, 0])
        cos_alto = int(cos_v >= 0.75)
        clase_cta = str(knn_scaled.predict([[item["tweets_hora"], item["pct_rt"], item["dias"]]])[0])
        es_bot = int(clase_cta == "bot")
        if es_bot and cos_alto:
            bots_detectados += 1
        muchos_seg = int(item["seguidores"] >= 2000)
        accion = str(
            arbol.predict(
                pd.DataFrame([[cos_alto, es_bot, muchos_seg]], columns=X_arb.columns)
            )[0]
        )
        decisiones_pipeline.append(
            {
                "cuenta": item["cuenta"],
                "coseno": round(cos_v, 3),
                "clasificacion_knn": clase_cta,
                "seguidores": item["seguidores"],
                "accion_protocolo": accion,
            }
        )
        print(
            f"  {item['cuenta']:14s} | cos={cos_v:.3f} | k-NN={clase_cta:6s} | "
            f"seg={item['seguidores']:5d} -> acción={accion}"
        )

    # --- Gráfica resumen de 3 paneles ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

    # Panel 1: Matriz de similitud coseno
    im = axes[0].imshow(sim_mat, cmap="YlGnBu", vmin=0, vmax=1)
    plt.colorbar(im, ax=axes[0], fraction=0.046)
    for i in range(4):
        for j in range(4):
            txt_col = "white" if sim_mat[i, j] > 0.55 else "black"
            axes[0].text(j, i, f"{sim_mat[i, j]:.2f}", ha="center", va="center", fontsize=10, fontweight="bold", color=txt_col)
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels([p["id"] for p in publicaciones])
    axes[0].set_yticks(range(4))
    axes[0].set_yticklabels(etiquetas_t, fontsize=8.5)
    axes[0].set_title("1. Similitud coseno entre mensajes")

    # Panel 2: Espacio k-NN (tweets/hora vs pct_rt)
    hum = cuentas_hist[cuentas_hist["etiqueta"] == "humano"]
    bot = cuentas_hist[cuentas_hist["etiqueta"] == "bot"]
    axes[1].scatter(hum["tweets_hora"], hum["pct_rt"], c="#2563eb", s=90, label="Humano (hist.)")
    axes[1].scatter(bot["tweets_hora"], bot["pct_rt"], c="#dc2626", s=90, label="Bot (hist.)")
    axes[1].scatter(N_sosp[0, 0], N_sosp[0, 1], c="#f59e0b", marker="*", s=220, edgecolor="k", label="Sospechosa N")
    axes[1].set_title("2. k-NN: Bot vs Humano")
    axes[1].set_xlabel("Tweets por hora")
    axes[1].set_ylabel("Proporción de retweets")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    # Panel 3: Proyección de alcance por minutos y número de bots
    mins_grid = np.linspace(0, 60, 61)
    for nb, col in [(0, "#16a34a"), (5, "#f59e0b"), (10, "#dc2626")]:
        preds_m = reg.predict(np.column_stack([mins_grid, np.full_like(mins_grid, nb)]))
        axes[2].plot(mins_grid, preds_m, lw=2.2, color=col, label=f"{nb} bots (@60m ≈ {preds_m[-1]:.0f})")
    axes[2].scatter(X_reg[:, 0], y_reg, c="black", s=35, zorder=4, label="Observados")
    axes[2].set_title("4. Regresión lineal: Alcance del rumor")
    axes[2].set_xlabel("Minutos transcurridos")
    axes[2].set_ylabel("Cuentas alcanzadas")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "pipeline_rumores_bots.png", dpi=150)
    plt.close(fig)

    resumen = {
        "similitud_coseno": {
            "matriz": np.round(sim_mat, 4).tolist(),
            "origen_timeline": origen["usuario"],
        },
        "knn_bot_humano": {
            "distancias_a_N": {c: round(float(d), 3) for c, d in zip(cuentas_hist["cuenta"], dists)},
            "prediccion_N": pred_scaled,
        },
        "arbol_protocolo": {
            "reglas": reglas_txt.strip(),
            "prediccion_caso_1_0_1": accion_nueva,
        },
        "regresion_alcance": {
            "beta_0": round(b0, 3),
            "beta_minutos": round(b_min, 3),
            "beta_bots": round(b_bots, 3),
            "alcance_60min_0_bots": round(alcance_60_0, 1),
            "alcance_60min_10_bots": round(alcance_60_10, 1),
        },
        "pipeline_encadenado": decisiones_pipeline,
    }
    resumen_path = OUT_DIR / "resumen.json"
    resumen_path.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResumen guardado en: {resumen_path}")


if __name__ == "__main__":
    main()
