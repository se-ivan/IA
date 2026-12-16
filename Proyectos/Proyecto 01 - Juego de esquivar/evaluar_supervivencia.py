#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import random
import statistics
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from juego_pygame_esquivar_centro import (  # noqa: E402
    Juego,
    accion_a_dirs,
    listar_modelos_guardados,
)

FPS = 45


def jugar_partidas(juego: Juego, politica, partidas: int, limite: int, semilla: int) -> list[int]:
    random.seed(semilla)  # las mismas partidas para todos los modelos
    vidas = []
    for _ in range(partidas):
        juego._reset()
        while juego.frames_vivos < limite:
            dx, dy = politica()
            juego._mover_jugador(dx, dy)
            juego._mover_pelotas()
            juego._mover_perseguidor()
            juego.frames_vivos += 1
            if juego._colision():
                break
        vidas.append(juego.frames_vivos)
    return vidas


def main() -> int:
    parser = argparse.ArgumentParser(description="Supervivencia de cada modelo.")
    parser.add_argument("--partidas", type=int, default=100)
    parser.add_argument("--limite", type=int, default=60, help="segundos máximos por partida")
    parser.add_argument("--ancho", type=int, default=1323, help="ancho de la ventana")
    parser.add_argument("--alto", type=int, default=859, help="alto de la ventana")
    parser.add_argument("--semilla", type=int, default=0)
    parser.add_argument(
        "--version",
        nargs="+",
        default=["actual"],
        help="versiones a evaluar (predeterminado: actual). Ej.: --version actual 20261210_224446",
    )
    parser.add_argument("--todas", action="store_true", help="evaluar todas las versiones guardadas")
    parser.add_argument("--listar", action="store_true", help="solo mostrar las versiones guardadas")
    args = parser.parse_args()

    juego = Juego(tamano=(args.ancho, args.alto))
    limite = args.limite * FPS

    politicas = {
        "quieto (referencia)": lambda: (0, 0),
        "al azar (referencia)": lambda: accion_a_dirs(random.randint(0, 8)),
    }
    guardados = listar_modelos_guardados(str(Path(__file__).resolve().parent))
    if args.listar:
        for version, tipo, ruta in guardados:
            print(f"{version:<30} {tipo}")
        return 0
    if not args.todas:
        guardados = [g for g in guardados if g[0] in args.version]
        faltan = set(args.version) - {g[0] for g in guardados}
        if faltan:
            print(f"(no se encontraron las versiones: {', '.join(sorted(faltan))}; usa --listar)")
    for version, tipo, ruta in guardados:
        msg = juego.cargar_modelo(tipo, None if version == "actual" else ruta, version)
        if juego.modelo_entrenado:
            modelo = juego.modelo
            v = getattr(juego, "modelo_version", 1)

            def politica(m=modelo, v=v):
                juego.modelo, juego.modelo_version, juego.modelo_entrenado = m, v, True
                return juego.decision_auto()

            politicas[f"{tipo} [{version}]"] = politica
        else:
            print(f"(se omite {tipo} [{version}]: {msg})")

    print(
        f"{args.partidas} partidas por modelo, ventana {args.ancho}x{args.alto}, "
        f"límite {args.limite} s\n"
    )
    print(f"{'modelo':<36}{'media':>8}{'mediana':>9}{'mejor':>8}{'llegó al límite':>17}")
    for nombre, politica in politicas.items():
        vidas = jugar_partidas(juego, politica, args.partidas, limite, args.semilla)
        seg = [v / FPS for v in vidas]
        completas = sum(v >= limite for v in vidas) / len(vidas)
        print(
            f"{nombre:<36}{statistics.mean(seg):>7.1f}s{statistics.median(seg):>8.1f}s"
            f"{max(seg):>7.1f}s{completas:>16.0%}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
