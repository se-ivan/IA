"""
Práctica 01 — Búsqueda A* y Acertijos de Espacio de Estados.

Basada en los temas de https://ealcaraz85.github.io/IA.io/:
- A* — Arriero, coyote, cabra y maíz
- Acertijos de IA: espacio de estados, lógica y poda
"""

from __future__ import annotations

import heapq
import json
import math
from collections import deque
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "salidas"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. A* — Arriero (A), Coyote (L), Cabra (C) y Maíz (M)
# =============================================================================
PIEZAS_ARRIERO = frozenset({"A", "L", "C", "M"})
ORDEN_ARRIERO = ["A", "L", "C", "M"]


def orilla_segura_arriero(orilla: frozenset[str]) -> tuple[bool, str]:
    if "A" in orilla:
        return True, "Arriero presente"
    if "L" in orilla and "C" in orilla:
        return False, "Coyote (L) y cabra (C) quedan solos"
    if "C" in orilla and "M" in orilla:
        return False, "Cabra (C) y maíz (M) quedan solos"
    return True, "Orilla sin conflicto"


def formato_estado_arriero(estado: tuple[frozenset[str], str]) -> str:
    izq, bote = estado
    der = PIEZAS_ARRIERO - izq
    s_izq = " ".join(p for p in ORDEN_ARRIERO if p in izq) or "—"
    s_der = " ".join(p for p in ORDEN_ARRIERO if p in der) or "—"
    flecha = "◄" if bote == "I" else "►"
    return f"[ {s_izq:7s} | {s_der:7s} ] {flecha}"


def heuristica_arriero(estado: tuple[frozenset[str], str]) -> int:
    """Piezas de {L, C, M} que aún NO están en la orilla derecha."""
    izq, _ = estado
    return sum(1 for p in ("L", "C", "M") if p in izq)


def sucesores_arriero(estado: tuple[frozenset[str], str]):
    """Genera todos los cruces posibles indicando cuáles se podan y cuáles son válidos."""
    izq, bote = estado
    der = PIEZAS_ARRIERO - izq
    origen = izq if bote == "I" else der
    nuevo_bote = "D" if bote == "I" else "I"
    direccion = "→" if bote == "I" else "←"

    candidatos = [("A",)] + [("A", p) for p in ("L", "C", "M") if p in origen]
    resultados = []
    for tripulacion in candidatos:
        mov = frozenset(tripulacion)
        if bote == "I":
            n_izq = izq - mov
            n_der = der | mov
        else:
            n_izq = izq | mov
            n_der = der - mov

        ok_i, mot_i = orilla_segura_arriero(n_izq)
        ok_d, mot_d = orilla_segura_arriero(n_der)
        valido = ok_i and ok_d
        motivo = "Ambas orillas seguras" if valido else (mot_i if not ok_i else mot_d)
        accion = f"{'+'.join(tripulacion)} {direccion}"
        resultados.append(((n_izq, nuevo_bote), accion, valido, motivo))
    return resultados


def resolver_arriero_astar():
    inicio = (PIEZAS_ARRIERO, "I")
    meta = (frozenset(), "D")

    # (f, h, g, orden_insercion, estado)
    heap = [(heuristica_arriero(inicio), heuristica_arriero(inicio), 0, 0, inicio)]
    mejor_g = {inicio: 0}
    padre: dict[tuple[frozenset[str], str], tuple[tuple[frozenset[str], str], str] | None] = {
        inicio: None
    }
    traza = []
    contador = 1
    expandidos = 0

    while heap:
        f, h, g, _, actual = heapq.heappop(heap)
        if g > mejor_g.get(actual, math.inf):
            continue
        expandidos += 1
        traza.append(
            {
                "iteracion": expandidos,
                "estado": formato_estado_arriero(actual),
                "g": g,
                "h": h,
                "f": f,
            }
        )
        if actual == meta:
            break

        for sig, accion, valido, _ in sucesores_arriero(actual):
            if not valido:
                continue
            ng = g + 1
            if ng < mejor_g.get(sig, math.inf):
                mejor_g[sig] = ng
                padre[sig] = (actual, accion)
                nh = heuristica_arriero(sig)
                heapq.heappush(heap, (ng + nh, nh, ng, contador, sig))
                contador += 1

    camino = []
    cur = meta
    while cur is not None:
        prev = padre[cur]
        accion = "(inicio)" if prev is None else prev[1]
        camino.append((cur, accion))
        cur = None if prev is None else prev[0]
    camino.reverse()

    return camino, traza, expandidos


def resolver_arriero_bfs():
    inicio = (PIEZAS_ARRIERO, "I")
    meta = (frozenset(), "D")
    cola = deque([(inicio, 0)])
    visitados = {inicio}
    expandidos = 0
    while cola:
        actual, g = cola.popleft()
        expandidos += 1
        if actual == meta:
            return g, expandidos
        for sig, _, valido, _ in sucesores_arriero(actual):
            if valido and sig not in visitados:
                visitados.add(sig)
                cola.append((sig, g + 1))
    return -1, expandidos


def graficar_espacio_arriero(camino):
    """Dibuja el grafo completo de estados válidos alcanzables y resalta la ruta A*."""
    inicio = (PIEZAS_ARRIERO, "I")
    visitados = {inicio: 0}
    aristas = []
    cola = deque([inicio])
    while cola:
        est = cola.popleft()
        d = visitados[est]
        for sig, accion, valido, _ in sucesores_arriero(est):
            if not valido:
                continue
            aristas.append((est, sig, accion))
            if sig not in visitados:
                visitados[sig] = d + 1
                cola.append(sig)

    ruta_estados = [est for est, _ in camino]
    ruta_aristas = {(ruta_estados[i], ruta_estados[i + 1]) for i in range(len(ruta_estados) - 1)}

    # Posicionar nodos por nivel BFS (columna) y desplazamiento vertical
    por_nivel: dict[int, list] = {}
    for est, niv in visitados.items():
        por_nivel.setdefault(niv, []).append(est)

    pos = {}
    for niv, nodos in sorted(por_nivel.items()):
        # Priorizar nodo de la ruta óptima en el centro/arriba
        nodos.sort(key=lambda e: (e not in ruta_estados, sorted(e[0])))
        k = len(nodos)
        for idx, est in enumerate(nodos):
            y = 0.0 if k == 1 else (0.9 - idx * 1.8 / (k - 1))
            pos[est] = (niv * 2.1, y)

    fig, ax = plt.subplots(figsize=(15, 5.5))
    ax.set_title(
        "Espacio de estados válidos — A* (Arriero, coyote, cabra y maíz)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )

    dibujadas = set()
    for u, v, accion in aristas:
        par = tuple(sorted([u, v], key=lambda s: (sorted(s[0]), s[1])))
        en_ruta = (u, v) in ruta_aristas
        if not en_ruta and par in dibujadas:
            continue
        dibujadas.add(par)
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        color = "#1d4ed8" if en_ruta else "#94a3b8"
        lw = 2.6 if en_ruta else 1.1
        style = "-|>" if en_ruta else "-"
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=38, shrinkB=38),
            zorder=2 if en_ruta else 1,
        )
        if en_ruta:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2 + 0.16
            ax.text(mx, my, accion, fontsize=8.5, color="#1e3a8a", ha="center", fontweight="bold")

    etiquetas_ruta = {
        est: ("E*" if i == len(ruta_estados) - 1 else f"E{i}")
        for i, est in enumerate(ruta_estados)
    }

    for est, (x, y) in pos.items():
        en_ruta = est in etiquetas_ruta
        izq, bote = est
        der = PIEZAS_ARRIERO - izq
        s_i = "".join(p for p in ORDEN_ARRIERO if p in izq) or "—"
        s_d = "".join(p for p in ORDEN_ARRIERO if p in der) or "—"
        h = heuristica_arriero(est)
        g = visitados[est]
        cod = etiquetas_ruta.get(est, "Alt")
        texto = f"{cod}: [{s_i}|{s_d}]\ng={g}, h={h}, f={g+h}"
        fc = "#dbeafe" if en_ruta else "#f1f5f9"
        ec = "#1d4ed8" if en_ruta else "#64748b"
        if cod == "E*":
            fc, ec = "#dcfce7", "#15803d"
        box = FancyBboxPatch(
            (x - 0.72, y - 0.28),
            1.44,
            0.56,
            boxstyle="round,pad=0.06",
            facecolor=fc,
            edgecolor=ec,
            linewidth=2.0 if en_ruta else 1.0,
            zorder=3,
        )
        ax.add_patch(box)
        ax.text(x, y, texto, ha="center", va="center", fontsize=8.0, zorder=4)

    ax.set_xlim(-1.2, max(x for x, _ in pos.values()) + 1.2)
    ax.set_ylim(-1.6, 1.6)
    ax.axis("off")
    plt.tight_layout()
    out_path = OUT_DIR / "espacio_estados_arriero.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# =============================================================================
# 2. Acertijo 1 — Maridos celosos (BFS con poda lógica)
# =============================================================================
PERSONAS_CELOSOS = frozenset({"H1", "W1", "H2", "W2", "H3", "W3"})


def grupo_seguro_celosos(grupo: frozenset[str]) -> bool:
    hombres = {p[1] for p in grupo if p.startswith("H")}
    if not hombres:
        return True
    for p in grupo:
        if p.startswith("W"):
            pareja = p[1]
            # Si hay otro hombre distinto a su marido, su marido debe estar presente
            if any(h != pareja for h in hombres) and pareja not in hombres:
                return False
    return True


def resolver_maridos_celosos():
    inicio = (PERSONAS_CELOSOS, "L")
    meta = (frozenset(), "R")
    cola = deque([inicio])
    padre: dict = {inicio: None}
    estados_explorados = 0

    while cola:
        izq, bote = cola.popleft()
        estados_explorados += 1
        if (izq, bote) == meta:
            break
        der = PERSONAS_CELOSOS - izq
        origen = sorted(izq if bote == "L" else der)
        nuevo_bote = "R" if bote == "L" else "L"
        dir_str = "→" if bote == "L" else "←"

        for tam in (1, 2):
            for trip in combinations(origen, tam):
                mov = frozenset(trip)
                if not grupo_seguro_celosos(mov):
                    continue
                n_izq = izq - mov if bote == "L" else izq | mov
                n_der = der | mov if bote == "L" else der - mov
                if not (grupo_seguro_celosos(n_izq) and grupo_seguro_celosos(n_der)):
                    continue
                sig = (n_izq, nuevo_bote)
                if sig not in padre:
                    padre[sig] = ((izq, bote), f"{', '.join(trip)} {dir_str}")
                    cola.append(sig)

    pasos = []
    cur = meta
    while cur is not None:
        prev = padre[cur]
        accion = "—" if prev is None else prev[1]
        izq, bote = cur
        der = PERSONAS_CELOSOS - izq
        pasos.append(
            {
                "accion": accion,
                "izq": " ".join(sorted(izq)) or "—",
                "der": " ".join(sorted(der)) or "—",
                "bote": bote,
            }
        )
        cur = None if prev is None else prev[0]
    pasos.reverse()
    return pasos, estados_explorados


# =============================================================================
# 3. Acertijo 2 — El puente y la linterna (optimización en 17 minutos)
# =============================================================================
TIEMPOS_PUENTE = {"A": 1, "B": 2, "C": 5, "D": 10}


def resolver_puente_linterna(limite_tiempo: int = 17):
    todos = frozenset(TIEMPOS_PUENTE.keys())
    inicio = (frozenset(), "C")  # (cruzados, linterna en Cerca/Lejos)
    meta = (todos, "L")

    # (tiempo, contador, estado, historial)
    heap = [(0, 0, inicio, [])]
    mejor_tiempo = {inicio: 0}
    contador = 1
    ramas_podadas_tiempo = 0
    estados_expandidos = 0

    while heap:
        t, _, (cruzados, lint), hist = heapq.heappop(heap)
        if t > mejor_tiempo.get((cruzados, lint), math.inf):
            continue
        estados_expandidos += 1
        if (cruzados, lint) == meta:
            return t, hist, estados_expandidos, ramas_podadas_tiempo

        if lint == "C":
            origen = sorted(todos - cruzados)
            opciones = list(combinations(origen, 2)) + list(combinations(origen, 1))
            for grupo in opciones:
                dt = max(TIEMPOS_PUENTE[p] for p in grupo)
                nt = t + dt
                if nt > limite_tiempo:
                    ramas_podadas_tiempo += 1
                    continue
                sig = (cruzados | frozenset(grupo), "L")
                if nt < mejor_tiempo.get(sig, math.inf):
                    mejor_tiempo[sig] = nt
                    heapq.heappush(
                        heap,
                        (
                            nt,
                            contador,
                            sig,
                            hist + [(f"{' + '.join(grupo)} →", dt, nt, sorted(sig[0]))],
                        ),
                    )
                    contador += 1
        else:
            origen = sorted(cruzados)
            opciones = list(combinations(origen, 1)) + list(combinations(origen, 2))
            for grupo in opciones:
                dt = max(TIEMPOS_PUENTE[p] for p in grupo)
                nt = t + dt
                if nt > limite_tiempo:
                    ramas_podadas_tiempo += 1
                    continue
                sig = (cruzados - frozenset(grupo), "C")
                if nt < mejor_tiempo.get(sig, math.inf):
                    mejor_tiempo[sig] = nt
                    heapq.heappush(
                        heap,
                        (
                            nt,
                            contador,
                            sig,
                            hist + [(f"{' + '.join(grupo)} ←", dt, nt, sorted(sig[0]))],
                        ),
                    )
                    contador += 1
    return -1, [], estados_expandidos, ramas_podadas_tiempo


# =============================================================================
# 4. Acertijo 3 — Flavio Josefo y el círculo de la muerte
# =============================================================================
def josefo_simulacion(n: int, k: int) -> tuple[int, list[int]]:
    circulo = list(range(1, n + 1))
    eliminados = []
    idx = 0
    while len(circulo) > 1:
        idx = (idx + k - 1) % len(circulo)
        eliminados.append(circulo.pop(idx))
    return circulo[0], eliminados


def josefo_recurrencia(n: int, k: int) -> int:
    res = 0
    for i in range(2, n + 1):
        res = (res + k) % i
    return res + 1


def josefo_cerrada_k2(n: int) -> int:
    m = int(math.floor(math.log2(n)))
    return 2 * (n - (1 << m)) + 1


def main():
    print("=" * 72)
    print("PRÁCTICA 01 — BÚSQUEDA A* Y ACERTIJOS DE ESPACIO DE ESTADOS")
    print("=" * 72)

    # --- 1. Arriero, coyote, cabra y maíz ---
    print("\n[1] A* — Arriero (A), Coyote (L), Cabra (C) y Maíz (M)")
    inicio = (PIEZAS_ARRIERO, "I")
    print("Poda desde E0:")
    poda_e0 = []
    for sig, accion, valido, motivo in sucesores_arriero(inicio):
        estado_txt = "SÍ" if valido else "NO (PODADA)"
        print(f"  - {accion:6s} -> {estado_txt:12s} | {motivo}")
        poda_e0.append({"accion": accion, "valida": valido, "motivo": motivo})

    camino, traza, exp_astar = resolver_arriero_astar()
    cruces_bfs, exp_bfs = resolver_arriero_bfs()

    print(f"\nSolución óptima A*: {len(camino) - 1} cruces (expandidos A*: {exp_astar}, BFS: {exp_bfs})")
    pasos_arriero = []
    for i, (est, accion) in enumerate(camino):
        cod = "E*" if i == len(camino) - 1 else f"E{i}"
        h = heuristica_arriero(est)
        f = i + h
        print(f"  {cod:2s} | {accion:6s} | {formato_estado_arriero(est)} | g={i} h={h} f={f}")
        pasos_arriero.append(
            {"codigo": cod, "accion": accion, "estado": formato_estado_arriero(est), "g": i, "h": h, "f": f}
        )

    # Verificación Parte 7 (ejercicios con lápiz y papel)
    e2_est = camino[2][0]
    e3_est = camino[3][0]
    e5_est = camino[5][0]
    a_solo_desde_e3 = [r for r in sucesores_arriero(e3_est) if r[1].startswith("A ←")][0]
    print("\nVerificación Parte 7 (ejercicios del apunte):")
    print(f"  - E2: g=2, h={heuristica_arriero(e2_est)}, f={2 + heuristica_arriero(e2_est)}")
    print(f"  - Desde E3, 'A ←' válido={a_solo_desde_e3[2]} ({a_solo_desde_e3[3]})")
    print(f"  - E5: h={heuristica_arriero(e5_est)} (solo falta C en derecha)")

    fig_path = graficar_espacio_arriero(camino)
    print(f"  -> Gráfica guardada en: {fig_path.name}")

    # --- 2. Maridos celosos ---
    print("\n[2] Acertijo — Maridos celosos (BFS con poda lógica)")
    pasos_celosos, exp_celosos = resolver_maridos_celosos()
    print(f"  Solución óptima: {len(pasos_celosos) - 1} viajes | Estados explorados: {exp_celosos} (de 128 brutos)")
    for idx, p in enumerate(pasos_celosos):
        print(f"  Paso {idx}: {p['accion']:10s} | L=[{p['izq']:17s}] | R=[{p['der']:17s}] | Bote={p['bote']}")

    # --- 3. Puente y linterna ---
    print("\n[3] Acertijo — El puente y la linterna (meta <= 17 min)")
    tiempo_opt, hist_puente, exp_puente, podas_t = resolver_puente_linterna(17)
    print(
        f"  Tiempo óptimo: {tiempo_opt} min | Estados expandidos: {exp_puente} | "
        f"Ramas podadas por t>17: {podas_t}"
    )
    for idx, (acc, dt, acum, lejos) in enumerate(hist_puente, 1):
        print(f"  Paso {idx}: {acc:10s} | +{dt:2d} min (acum={acum:2d}) | Lejos={','.join(lejos)}")

    # --- 4. Flavio Josefo ---
    print("\n[4] Acertijo — Flavio Josefo")
    j7_sim, elim7 = josefo_simulacion(7, 2)
    j7_rec = josefo_recurrencia(7, 2)
    j7_cer = josefo_cerrada_k2(7)

    j41_sim, _ = josefo_simulacion(41, 2)
    j41_rec = josefo_recurrencia(41, 2)
    j41_cer = josefo_cerrada_k2(41)
    assert j7_sim == j7_rec == j7_cer == 7
    assert j41_sim == j41_rec == j41_cer == 19

    print(f"  Ejemplo manual (n=7, k=2): sobreviviente={j7_sim} | orden eliminación={elim7}")
    print(f"  Caso histórico (n=41, k=2): sim={j41_sim}, O(n)={j41_rec}, O(log n)={j41_cer}")

    resumen = {
        "arriero_astar": {
            "cruces_optimos": len(camino) - 1,
            "expandidos_astar": exp_astar,
            "expandidos_bfs": exp_bfs,
            "poda_e0": poda_e0,
            "pasos": pasos_arriero,
            "ejercicios_parte_7": {
                "E2": {"g": 2, "h": heuristica_arriero(e2_est), "f": 2 + heuristica_arriero(e2_est)},
                "E3_A_solo_valido": a_solo_desde_e3[2],
                "E3_A_solo_motivo": a_solo_desde_e3[3],
                "E5_h": heuristica_arriero(e5_est),
            },
        },
        "maridos_celosos": {
            "viajes_optimos": len(pasos_celosos) - 1,
            "estados_explorados": exp_celosos,
            "espacio_bruto": 128,
            "pasos": pasos_celosos,
        },
        "puente_linterna": {
            "tiempo_optimo_min": tiempo_opt,
            "estados_expandidos": exp_puente,
            "ramas_podadas_tiempo": podas_t,
            "pasos": [
                {"accion": a, "delta_t": dt, "acumulado": ac, "lado_lejano": lj}
                for a, dt, ac, lj in hist_puente
            ],
        },
        "flavio_josefo": {
            "n7_k2": {"sobreviviente": j7_sim, "eliminados": elim7},
            "n41_k2": {"sobreviviente": j41_sim, "coinciden_tres_metodos": True},
        },
    }
    resumen_path = OUT_DIR / "resumen.json"
    resumen_path.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResumen guardado en: {resumen_path}")


if __name__ == "__main__":
    main()
