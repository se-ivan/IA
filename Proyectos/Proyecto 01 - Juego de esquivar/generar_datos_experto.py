#!/usr/bin/env python3
"""Genera partidas automáticamente con un "bot experto" que mira hacia el futuro.

En cada fotograma el bot prueba las 9 acciones: para cada una simula los
próximos fotogramas (las pelotas rebotan igual que en el juego y el
perseguidor te sigue) y elige la que deja más espacio libre a las amenazas,
sin acercarse a las esquinas. No es perfecto, pero esquiva mucho mejor que el
promedio y nunca se cansa.

Las partidas se guardan en ``datos_experto/`` con el mismo formato que las
tuyas, así que puedes entrenar con ellas solas o mezclarlas con las tuyas:

    python generar_datos_experto.py --minutos 15
    python entrenar_modelos.py datos datos_experto     # tus datos + experto
    python entrenar_modelos.py datos_experto           # solo experto

Ojo: con datos del experto el modelo imita al bot, no a ti.

Modo DAgger (``--con-modelo mlp``): el que juega es TU modelo entrenado,
pero cada fotograma se etiqueta con lo que habría hecho el experto. Así el
modelo aprende a salir de las situaciones a las que él mismo se mete (y que
el experto nunca visitó). Repite el ciclo generar -> entrenar 3 o 4 veces:

    python generar_datos_experto.py --con-modelo mlp --minutos 10
    python entrenar_modelos.py datos_experto --modelos mlp --rapido

O todo de una vez (experto + 3 rondas de DAgger, entrenando entre rondas):

    python generar_datos_experto.py --rondas 3
"""

from __future__ import annotations

import argparse
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from juego_pygame_esquivar_centro import Juego, accion_a_dirs  # noqa: E402

FPS = 45


class Experto:
    def __init__(self, juego: Juego, horizonte: int = 24, constancia: float = 0.15) -> None:
        self.j = juego
        self.horizonte = horizonte
        self.constancia = constancia  # premio por no cambiar de acción a cada rato
        self.ultima = 0

    def _puntaje(self, accion: int) -> float:
        j = self.j
        dx, dy = accion_a_dirs(accion)
        pw, ph = j.jugador.w / 2, j.jugador.h / 2
        px, py = float(j.jugador.centerx), float(j.jugador.centery)
        bolas = [
            [p.rect.centerx, p.rect.centery, p.vx, p.vy, p.rect.w / 2] for p in j.pelotas
        ]
        cx, cy = j.perseguidor.x, j.perseguidor.y
        cr, cv = j.perseguidor.radio, j.perseguidor.velocidad
        peor = float("inf")
        for t in range(1, self.horizonte + 1):
            px = min(max(px + dx * j.speed, pw), j.w - pw)
            py = min(max(py + dy * j.speed, ph), j.h - ph)
            for b in bolas:
                b[0] += int(b[2])
                b[1] += int(b[3])
                if b[0] - b[4] <= 0 or b[0] + b[4] >= j.w:
                    b[2] = -b[2]
                if b[1] - b[4] <= 0 or b[1] + b[4] >= j.h:
                    b[3] = -b[3]
                # Holgura con caja del jugador (rectángulo contra círculo).
                hx = max(abs(b[0] - px) - pw, 0.0)
                hy = max(abs(b[1] - py) - ph, 0.0)
                holgura = math.hypot(hx, hy) - b[4]
                # Lo que pasa pronto importa más que lo lejano.
                peor = min(peor, holgura + 2.0 * t)
            d = math.hypot(px - cx, py - cy) or 1.0
            cx += cv * (px - cx) / d
            cy += cv * (py - cy) / d
            hx = max(abs(cx - px) - pw, 0.0)
            hy = max(abs(cy - py) - ph, 0.0)
            peor = min(peor, math.hypot(hx, hy) - cr + 2.0 * t)
        # Al final del horizonte: lejos del perseguidor y lejos de las esquinas.
        lejos = math.hypot(px - cx, py - cy) / math.hypot(j.w, j.h)
        centro = 1 - (abs(px / j.w - 0.5) + abs(py / j.h - 0.5))
        return min(peor, 150.0) + 60.0 * lejos + 40.0 * centro

    def decidir(self) -> tuple[int, int]:
        puntajes = [self._puntaje(a) for a in range(9)]
        puntajes[self.ultima] += self.constancia * 100 / 10
        self.ultima = max(range(9), key=puntajes.__getitem__)
        return accion_a_dirs(self.ultima)


def generar(juego: Juego, experto: Experto, minutos: float, limite_s: float, con_modelo) -> None:
    objetivo = int(minutos * 60 * FPS)
    limite = int(limite_s * FPS)
    juego.datos.clear()
    juego.exportados = 0
    juego._reset()
    experto.ultima = 0
    inicio = time.perf_counter()
    vidas = []
    while len(juego.datos) < objetivo:
        dx, dy = experto.decidir()
        juego.registrar(dx, dy)  # la etiqueta siempre es la del experto
        if con_modelo:
            dx, dy = juego.decision_auto()  # pero se mueve como decide el modelo
        juego._mover_jugador(dx, dy)
        juego._mover_pelotas()
        juego._mover_perseguidor()
        juego.frames_vivos += 1
        if juego._colision() or juego.frames_vivos >= limite:
            vidas.append(juego.frames_vivos)
            # No se marca el choque: las etiquetas del experto son buenas hasta
            # el final, y los fotogramas justo antes de chocar son los que más
            # enseñan (así el entrenamiento no los descarta).
            juego._reset()
            experto.ultima = 0
            quien = f"modelo {con_modelo}" if con_modelo else "experto"
            print(
                f"\r{len(juego.datos) / objetivo:6.1%}  partidas: {len(vidas)}  "
                f"supervivencia media ({quien}): {sum(vidas) / len(vidas) / FPS:.1f} s",
                end="",
                flush=True,
            )
    print()

    # Guardar en datos_experto/ (no se mezcla con tus partidas).
    import juego_pygame_esquivar_centro as mod

    mod.DATOS_DIR = "datos_experto"
    print(juego.exportar_csv())
    print(f"Tiempo: {time.perf_counter() - inicio:.0f} s")


def entrenar(modelo: str, version: str) -> None:
    archivo = {"mlp": "mlp", "arbol": "arbol_decision"}[modelo]
    carpeta = Path(__file__).resolve().parent
    print(f"Entrenando {archivo} con datos_experto/ ...")
    subprocess.run(
        [
            sys.executable,
            str(carpeta / "entrenar_modelos.py"),
            str(carpeta / "datos_experto"),
            "--modelos",
            archivo,
            "--rapido",
            "--version",
            version,
        ],
        check=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Genera partidas con el bot experto.")
    parser.add_argument("--minutos", type=float, default=10, help="minutos de juego a generar")
    parser.add_argument("--limite", type=float, default=60, help="segundos máximos por partida")
    parser.add_argument("--ancho", type=int, default=1323)
    parser.add_argument("--alto", type=int, default=859)
    parser.add_argument("--semilla", type=int, default=None)
    parser.add_argument(
        "--con-modelo",
        choices=["mlp", "arbol"],
        help="DAgger: juega tu modelo y el experto etiqueta cada fotograma",
    )
    parser.add_argument(
        "--rondas",
        type=int,
        default=0,
        help="hacer todo solo: experto + entrenar + N rondas de DAgger (ej.: --rondas 3)",
    )
    parser.add_argument(
        "--modelo",
        choices=["mlp", "arbol"],
        default="mlp",
        help="modelo que se entrena con --rondas (predeterminado: mlp)",
    )
    args = parser.parse_args()

    if args.semilla is not None:
        random.seed(args.semilla)
    juego = Juego(tamano=(args.ancho, args.alto))
    experto = Experto(juego)
    if args.rondas > 0:
        # Ronda 0: solo el experto. Luego: entrenar, jugar con el modelo y
        # que el experto corrija, y volver a entrenar con todo.
        sello = time.strftime("%Y%m%d_%H%M")
        generar(juego, experto, args.minutos, args.limite, None)
        entrenar(args.modelo, f"dagger_{args.modelo}_{sello}_ronda0")
        for ronda in range(1, args.rondas + 1):
            print(f"\n=== Ronda DAgger {ronda} de {args.rondas} ===")
            msg = juego.cargar_modelo(args.modelo)
            if not juego.modelo_entrenado:
                print(f"Error: {msg}", file=sys.stderr)
                return 1
            generar(juego, experto, args.minutos / 2, args.limite, args.modelo)
            entrenar(args.modelo, f"dagger_{args.modelo}_{sello}_ronda{ronda}")
        print(
            f"\nListo. En el juego presiona {'12'[['mlp', 'arbol'].index(args.modelo)]}"
            " y luego A. Para medirlo: python evaluar_supervivencia.py"
        )
        return 0

    if args.con_modelo:
        msg = juego.cargar_modelo(args.con_modelo)
        if not juego.modelo_entrenado:
            print(f"Error: {msg}", file=sys.stderr)
            return 1
        print(f"DAgger: juega el modelo '{args.con_modelo}', etiqueta el experto.")
    generar(juego, experto, args.minutos, args.limite, args.con_modelo)
    print("Ahora entrena: python entrenar_modelos.py datos_experto --rapido")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
