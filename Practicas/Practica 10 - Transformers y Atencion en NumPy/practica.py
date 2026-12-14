"""
Práctica 10 — Transformers y Mecanismo de Atención Escalada en NumPy.

Basada en https://ealcaraz85.github.io/IA.io/:
- Transformers — teoría y práctica (P1, Máscara causal, Multi-Head)
- Actividades — Entender Transformers (Actividades 1, 2, 3, 4, 9 y 14)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "salidas"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def scaled_dot_product_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    mask: np.ndarray | None = None,
    escalar: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Attention(Q, K, V) = softmax((Q K^T) / sqrt(d_k)) V."""
    d_k = Q.shape[-1]
    scores = Q @ np.swapaxes(K, -2, -1)
    if escalar:
        scores = scores / np.sqrt(d_k)
    if mask is not None:
        scores = np.where(mask, scores, -1e9)
    weights = softmax(scores, axis=-1)
    return weights @ V, weights


def multi_head_attention(
    X: np.ndarray,
    Wq_list: list[np.ndarray],
    Wk_list: list[np.ndarray],
    Wv_list: list[np.ndarray],
    Wo: np.ndarray,
    mask: np.ndarray | None = None,
):
    cabezas_out = []
    cabezas_pesos = []
    for Wq, Wk, Wv in zip(Wq_list, Wk_list, Wv_list):
        Q = X @ Wq
        K = X @ Wk
        V = X @ Wv
        out_h, w_h = scaled_dot_product_attention(Q, K, V, mask=mask)
        cabezas_out.append(out_h)
        cabezas_pesos.append(w_h)
    concat = np.concatenate(cabezas_out, axis=-1)
    return concat @ Wo, cabezas_pesos


def entropia_promedio(pesos: np.ndarray) -> float:
    p = np.clip(pesos, 1e-12, 1.0)
    return float(np.mean(-np.sum(p * np.log(p), axis=-1)))


def coseno(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    print("=" * 72)
    print("PRÁCTICA 10 — TRANSFORMERS Y ATENCIÓN ESCALADA EN NUMPY")
    print("=" * 72)

    # --- 1. P1: Atención escalada y máscara causal (ejemplo exacto del apunte) ---
    print("\n[1] P1 — Atención escalada en NumPy (T=6, d_k=8) y máscara causal")
    rng = np.random.default_rng(42)
    T, d_k = 6, 8
    Q = K = V = rng.standard_normal((1, T, d_k))
    out_p1, attn_p1 = scaled_dot_product_attention(Q, K, V)
    mascara_causal_p1 = np.tril(np.ones((T, T), dtype=bool))
    _, attn_causal_p1 = scaled_dot_product_attention(Q, K, V, mask=mascara_causal_p1)

    print(f"  Forma salida: {out_p1.shape} | Suma de cada fila = {np.round(attn_p1[0].sum(axis=-1), 4)}")
    print(f"  Fila 3 con máscara causal (posiciones futuras=0): {np.round(attn_causal_p1[0, 3], 4)}")
    assert np.allclose(attn_p1.sum(axis=-1), 1.0)
    assert np.allclose(attn_causal_p1[0, 3, 4:], 0.0, atol=1e-9)

    # --- 2. Actividades 1 y 3: "EL GATO COME PESCADO" (Bidireccional vs Causal) ---
    print("\n[2] Actividades 1 y 3 — 'EL GATO COME PESCADO' (Encoder vs Decoder)")
    tokens_gato = ["EL", "GATO", "COME", "PESCADO"]
    # Dimensiones interpretables: [articulo, agente_animal, accion_comer, alimento]
    emb_gato = np.array(
        [
            [2.0, 0.8, 0.1, 0.1],  # EL
            [0.6, 2.2, 1.5, 0.6],  # GATO
            [0.1, 1.6, 2.0, 1.8],  # COME (se relaciona con GATO y PESCADO)
            [0.1, 0.5, 1.7, 2.3],  # PESCADO
        ],
        dtype=float,
    )
    _, w_bidi = scaled_dot_product_attention(emb_gato, emb_gato, emb_gato)
    mask_4 = np.tril(np.ones((4, 4), dtype=bool))
    _, w_causal = scaled_dot_product_attention(emb_gato, emb_gato, emb_gato, mask=mask_4)

    print("  Fila COME (bidireccional):", dict(zip(tokens_gato, np.round(w_bidi[2], 3).tolist())))
    print("  Fila COME (causal):       ", dict(zip(tokens_gato, np.round(w_causal[2], 3).tolist())))
    assert w_causal[2, 3] < 1e-9, "Con máscara causal, COME no puede ver PESCADO"

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, mat, titulo in [
        (axes[0], w_bidi, "Atención bidireccional (Encoder / BERT)"),
        (axes[1], w_causal, "Atención con máscara causal (Decoder / GPT)"),
    ]:
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                txt_col = "white" if mat[i, j] > 0.55 else "black"
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=10, fontweight="bold", color=txt_col)
        ax.set_xticks(range(4))
        ax.set_xticklabels(tokens_gato)
        ax.set_yticks(range(4))
        ax.set_yticklabels(tokens_gato)
        ax.set_xlabel("Clave (Key)")
        ax.set_ylabel("Consulta (Query)")
        ax.set_title(titulo)
        plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "atencion_bidireccional_vs_causal.png", dpi=150)
    plt.close(fig)

    # --- 3. Actividad 2: Palabra ambigua "BANCO" en dos contextos ---
    print("\n[3] Actividad 2 — Palabra ambigua 'BANCO' (río vs finanzas)")
    # Ejes semánticos: [naturaleza/agua, finanzas/dinero, movimiento/verbo, funcion_gramatical]
    diccionario = {
        "FUIMOS": np.array([0.2, 0.2, 2.0, 0.5]),
        "AL": np.array([0.1, 0.1, 0.3, 1.8]),
        "BANCO": np.array([1.7, 1.7, 0.2, 0.1]),  # Ambigua: ambos sentidos presentes
        "DEL": np.array([0.5, 0.1, 0.1, 1.7]),
        "RIO": np.array([3.2, 0.0, 0.1, 0.1]),
        "A": np.array([0.0, 0.1, 0.4, 1.8]),
        "SACAR": np.array([0.0, 2.4, 1.6, 0.1]),
        "DINERO": np.array([0.0, 3.2, 0.2, 0.1]),
    }

    frase_a = ["FUIMOS", "AL", "BANCO", "DEL", "RIO"]
    frase_b = ["FUIMOS", "AL", "BANCO", "A", "SACAR", "DINERO"]
    Xa = np.stack([diccionario[t] for t in frase_a])
    Xb = np.stack([diccionario[t] for t in frase_b])

    out_a, wa = scaled_dot_product_attention(Xa, Xa, Xa)
    out_b, wb = scaled_dot_product_attention(Xb, Xb, Xb)

    vec_banco_rio = out_a[2]
    vec_banco_dinero = out_b[2]
    sim_rio_a = coseno(vec_banco_rio, diccionario["RIO"])
    sim_din_a = coseno(vec_banco_rio, diccionario["DINERO"])
    sim_rio_b = coseno(vec_banco_dinero, diccionario["RIO"])
    sim_din_b = coseno(vec_banco_dinero, diccionario["DINERO"])

    print("  Frase A ('FUIMOS AL BANCO DEL RIO') -> atención desde BANCO:")
    print("   ", dict(zip(frase_a, np.round(wa[2], 3).tolist())))
    print(f"    Coseno BANCO_ctx_A con RIO={sim_rio_a:.3f} vs DINERO={sim_din_a:.3f}")
    print("  Frase B ('FUIMOS AL BANCO A SACAR DINERO') -> atención desde BANCO:")
    print("   ", dict(zip(frase_b, np.round(wb[2], 3).tolist())))
    print(f"    Coseno BANCO_ctx_B con RIO={sim_rio_b:.3f} vs DINERO={sim_din_b:.3f}")
    assert sim_rio_a > sim_din_a and sim_din_b > sim_rio_b

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].bar(frase_a, wa[2], color="#0284c7")
    axes[0].set_ylim(0, 0.75)
    axes[0].set_title("Atención desde 'BANCO' — Frase A (contexto río)")
    axes[0].set_ylabel("Peso de atención")
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(frase_b, wb[2], color="#16a34a")
    axes[1].set_ylim(0, 0.75)
    axes[1].set_title("Atención desde 'BANCO' — Frase B (contexto dinero)")
    axes[1].set_ylabel("Peso de atención")
    axes[1].grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "palabra_ambigua_banco.png", dpi=150)
    plt.close(fig)

    # --- 4. Actividad 4 (Multi-Head) y Actividad 9 (Máscara de Padding) ---
    print("\n[4] Actividades 4 y 9 — Multi-Head Attention (2 cabezas) y Máscara de Padding")
    # 2 cabezas de dimensión 2 sobre emb_gato (4 -> 2 cabezas x 2 -> 4)
    Wq1 = np.array([[1, 0], [0, 1], [0, 0], [0, 0]], dtype=float)  # Criterio sintáctico (artículo/agente)
    Wk1 = Wq1.copy()
    Wv1 = Wq1.copy()
    Wq2 = np.array([[0, 0], [0, 0], [1, 0], [0, 1]], dtype=float)  # Criterio semántico (acción/alimento)
    Wk2 = Wq2.copy()
    Wv2 = Wq2.copy()
    Wo = np.eye(4)
    mha_out, mha_pesos = multi_head_attention(emb_gato, [Wq1, Wq2], [Wk1, Wk2], [Wv1, Wv2], Wo)
    print(f"  Multi-Head salida shape: {mha_out.shape}")
    print("  Cabeza 1 (sintaxis) desde COME:", dict(zip(tokens_gato, np.round(mha_pesos[0][2], 3).tolist())))
    print("  Cabeza 2 (semántica) desde COME:", dict(zip(tokens_gato, np.round(mha_pesos[1][2], 3).tolist())))

    # Padding mask (frase con 2 tokens reales + 2 <PAD>)
    X_pad = np.vstack([emb_gato[:2], np.zeros((2, 4))])
    valid_keys = np.array([True, True, False, False])
    mask_pad = np.broadcast_to(valid_keys[None, :], (4, 4))
    _, w_pad = scaled_dot_product_attention(X_pad, X_pad, X_pad, mask=mask_pad)
    print(f"  Máscara de padding (pesos en columnas <PAD> para GATO): {np.round(w_pad[1, 2:], 6).tolist()}")
    assert np.allclose(w_pad[:, 2:], 0.0, atol=1e-9)

    # --- 5. Actividad 14: Efecto de escalar por sqrt(d_k) (evitar saturación) ---
    print("\n[5] Actividad 14 — Efecto de escalar por sqrt(d_k) sobre la saturación de softmax")
    dims = [4, 16, 64, 256, 512]
    ent_con, ent_sin = [], []
    maxw_con, maxw_sin = [], []
    for dk in dims:
        q_t = rng.standard_normal((20, 12, dk))
        k_t = rng.standard_normal((20, 12, dk))
        v_t = rng.standard_normal((20, 12, dk))
        _, wc = scaled_dot_product_attention(q_t, k_t, v_t, escalar=True)
        _, ws = scaled_dot_product_attention(q_t, k_t, v_t, escalar=False)
        ent_con.append(entropia_promedio(wc))
        ent_sin.append(entropia_promedio(ws))
        maxw_con.append(float(np.mean(np.max(wc, axis=-1))))
        maxw_sin.append(float(np.mean(np.max(ws, axis=-1))))
        print(
            f"  d_k={dk:3d} | CON /sqrt(d_k): entropía={ent_con[-1]:.3f}, max_w={maxw_con[-1]:.3f} "
            f"| SIN escalar: entropía={ent_sin[-1]:.3f}, max_w={maxw_sin[-1]:.3f}"
        )
    assert ent_con[-1] > ent_sin[-1] * 3.0, "Sin escalar, softmax debe saturarse (baja entropía)"

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].plot(dims, ent_con, "g-o", lw=2.2, label="Con escalado (÷ √d_k)")
    axes[0].plot(dims, ent_sin, "r--s", lw=2.2, label="Sin escalado")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(dims)
    axes[0].set_xticklabels([str(d) for d in dims])
    axes[0].set_title("Entropía de Softmax vs dimensión d_k")
    axes[0].set_xlabel("Dimensión d_k (escala log2)")
    axes[0].set_ylabel("Entropía media (nats)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(dims, maxw_con, "g-o", lw=2.2, label="Con escalado (÷ √d_k)")
    axes[1].plot(dims, maxw_sin, "r--s", lw=2.2, label="Sin escalado (colapsa a 1.0)")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(dims)
    axes[1].set_xticklabels([str(d) for d in dims])
    axes[1].set_ylim(0, 1.08)
    axes[1].set_title("Peso máximo promedio de atención (saturación)")
    axes[1].set_xlabel("Dimensión d_k (escala log2)")
    axes[1].set_ylabel("max(peso de atención)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "efecto_escala_sqrt_dk.png", dpi=150)
    plt.close(fig)

    resumen = {
        "p1_scaled_attention": {
            "salida_shape": list(out_p1.shape),
            "fila_3_causal": np.round(attn_causal_p1[0, 3], 4).tolist(),
        },
        "actividad_1_y_3_gato": {
            "come_bidireccional": dict(zip(tokens_gato, np.round(w_bidi[2], 4).tolist())),
            "come_causal": dict(zip(tokens_gato, np.round(w_causal[2], 4).tolist())),
        },
        "actividad_2_banco_ambiguo": {
            "atencion_frase_A_rio": dict(zip(frase_a, np.round(wa[2], 4).tolist())),
            "atencion_frase_B_dinero": dict(zip(frase_b, np.round(wb[2], 4).tolist())),
            "coseno_ctx_A": {"con_RIO": round(sim_rio_a, 4), "con_DINERO": round(sim_din_a, 4)},
            "coseno_ctx_B": {"con_RIO": round(sim_rio_b, 4), "con_DINERO": round(sim_din_b, 4)},
        },
        "actividad_9_padding_pesos_pad_max": float(np.max(w_pad[:, 2:])),
        "actividad_14_sqrt_dk": [
            {
                "d_k": dk,
                "entropia_escalada": round(ec, 4),
                "entropia_sin_escalar": round(es, 4),
                "max_peso_escalado": round(mc, 4),
                "max_peso_sin_escalar": round(ms, 4),
            }
            for dk, ec, es, mc, ms in zip(dims, ent_con, ent_sin, maxw_con, maxw_sin)
        ],
    }
    resumen_path = OUT_DIR / "resumen.json"
    resumen_path.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResumen guardado en: {resumen_path}")


if __name__ == "__main__":
    main()
