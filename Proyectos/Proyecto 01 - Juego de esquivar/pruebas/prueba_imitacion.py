#!/usr/bin/env python3
"""
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

PROYECTO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROYECTO))

import entrenar_modelos as em  # noqa: E402
from configuracion import (  # noqa: E402
    ACCION_IZQUIERDA,
    ACCION_QUIETO,
    ARCHIVOS_MODELO,
    COLUMNAS_CSV,
    FPS,
)
from juego_pygame_esquivar_centro import Juego, accion_a_dirs, dirs_a_accion  # noqa: E402

# --- Configuración de las pruebas ---
TAMANO_VENTANA_PRUEBA = (1323, 859)
# Fracción máxima de fotogramas en que el modelo puede moverse cuando tú
# estuviste quieto la mayor parte del tiempo.
MAX_MOVIMIENTO = 0.05
MIN_IZQUIERDA = 0.8  # control: si siempre vas a la izquierda
MIN_MOVIMIENTO = 0.5  # control: si siempre te mueves
SEMILLAS = (0, 1, 2, 3)
MAX_TEMBLOR_POR_SEGUNDO = 0.2  # veces por segundo que va A, B y regresa a A

_juego: Juego | None = None


def juego() -> Juego:
    global _juego
    if _juego is None:
        _juego = Juego(tamano=TAMANO_VENTANA_PRUEBA)
    return _juego


def simular_manual(j: Juego, fases: list[tuple[float, object]]) -> None:
    """Juega como en modo manual. Cada fase es (segundos, política).

    La política recibe el número de fotograma y devuelve (dx, dy), igual que
    las teclas. Se registra cada fotograma igual que en Juego.jugar().
    """
    j.datos.clear()
    j.exportados = 0
    j._reset()
    frame = 0
    for segundos, politica in fases:
        for _ in range(int(segundos * FPS)):
            dx, dy = politica(frame)
            j.registrar(dx, dy)
            j._mover_jugador(dx, dy)
            j._mover_pelotas()
            j._mover_perseguidor()
            j.frames_vivos += 1
            frame += 1
            if j._colision():
                j.marcar_choque()
                j._reset()


def guardar_csv(j: Juego, carpeta: Path) -> Path:
    ruta = carpeta / "sesion.csv"
    with ruta.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS_CSV)
        w.writeheader()
        for s in j.datos:
            w.writerow(asdict(s))
    return ruta


def jugar_auto(j: Juego, segundos: float) -> list[int]:
    """Deja jugar al modelo cargado y devuelve la acción de cada fotograma."""
    acciones = []
    j._reset()
    for _ in range(int(segundos * FPS)):
        dx, dy = j.decision_auto()
        acciones.append(dirs_a_accion(dx, dy))
        j._mover_jugador(dx, dy)
        j._mover_pelotas()
        j._mover_perseguidor()
        j.frames_vivos += 1
        if j._colision():
            j._reset()
    return acciones


def entrenar_y_jugar(fases, segundos_auto: float = 60, semilla: int = 0) -> dict[str, dict]:
    """Simula la sesión, entrena MLP y árbol, y los pone a jugar."""
    random.seed(semilla)
    j = juego()
    simular_manual(j, fases)
    acciones_humano = [s.accion for s in j.datos]
    resultados = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        csv_path = guardar_csv(j, tmp)
        em.entrenar([csv_path], salida=tmp / "modelos", validar=False, log=lambda _: None)
        for tipo, archivo in ARCHIVOS_MODELO.items():
            msg = j.cargar_modelo(tipo, str(tmp / "modelos" / archivo), "prueba")
            assert j.modelo_entrenado, msg
            random.seed(semilla + 1)
            acciones = jugar_auto(j, segundos_auto)
            n = len(acciones)
            resultados[tipo] = {
                "se_mueve": sum(a != ACCION_QUIETO for a in acciones) / n,
                "por_accion": {a: acciones.count(a) / n for a in set(acciones)},
            "temblor_s": sum(
                1 for i in range(2, n) if acciones[i] == acciones[i - 2] != acciones[i - 1]
            ) / n * FPS,
            }
    n = len(acciones_humano)
    resultados["humano"] = {
        "se_mueve": sum(a != ACCION_QUIETO for a in acciones_humano) / n,
        "fotogramas": n,
    }
    j.modelo = None
    j.modelo_entrenado = False
    return resultados


# --- Políticas que simulan tus teclas ---------------------------------------
def moverse_al_azar(cada: int = 20):
    """Cambia de dirección (de las 8) cada `cada` fotogramas, como al jugar."""
    estado = {"dir": (1, 0)}

    def politica(frame: int):
        if frame % cada == 0:
            estado["dir"] = accion_a_dirs(random.randint(1, 8))
        return estado["dir"]

    return politica


def dar_vueltas(cada: int = 18):
    """Gira por las 8 direcciones en orden, como dar vueltas en el centro."""
    orden = [1, 6, 4, 8, 2, 7, 3, 5]  # arriba, arr-der, der, aba-der, abajo, aba-izq, izq, arr-izq

    def politica(frame: int):
        return accion_a_dirs(orden[(frame // cada) % len(orden)])

    return politica


def quieto(_frame: int):
    return 0, 0


def izquierda(_frame: int):
    return -1, 0


# --- Pruebas -----------------------------------------------------------------
def test_moverse_15s_y_quedarse_quieto_el_modelo_no_se_mueve(
    segundos_quieto: float = 90, semillas: tuple[int, ...] = SEMILLAS
):
    """Se repite con varias semillas (partidas distintas) para que no sea suerte."""
    peor = None
    for semilla in semillas:
        r = entrenar_y_jugar([(15, moverse_al_azar()), (segundos_quieto, quieto)], semilla=semilla)
        for tipo in ARCHIVOS_MODELO:
            assert r[tipo]["se_mueve"] <= MAX_MOVIMIENTO, (
                f"semilla {semilla}: {tipo} se movió el {r[tipo]['se_mueve']:.1%} del tiempo; "
                f"tú solo el {r['humano']['se_mueve']:.1%}"
            )
        if peor is None:
            peor = r
        else:
            for tipo in ARCHIVOS_MODELO:
                if r[tipo]["se_mueve"] > peor[tipo]["se_mueve"]:
                    peor[tipo] = r[tipo]
    return peor


def test_control_si_vas_a_la_izquierda_el_modelo_va_a_la_izquierda():
    r = entrenar_y_jugar([(5, quieto), (60, izquierda)])
    for tipo in ARCHIVOS_MODELO:
        izq = r[tipo]["por_accion"].get(ACCION_IZQUIERDA, 0.0)
        assert izq >= MIN_IZQUIERDA, f"{tipo} fue a la izquierda solo el {izq:.1%} del tiempo"
    return r


def test_control_si_te_mueves_el_modelo_se_mueve():
    r = entrenar_y_jugar([(5, quieto), (90, moverse_al_azar())])
    for tipo in ARCHIVOS_MODELO:
        assert r[tipo]["se_mueve"] >= MIN_MOVIMIENTO, (
            f"{tipo} solo se movió el {r[tipo]['se_mueve']:.1%} del tiempo"
        )
    return r


def test_si_das_vueltas_el_modelo_no_tiembla():
    r = entrenar_y_jugar([(60, dar_vueltas())])
    for tipo in ARCHIVOS_MODELO:
        assert r[tipo]["temblor_s"] <= MAX_TEMBLOR_POR_SEGUNDO, (
            f"{tipo} tembló {r[tipo]['temblor_s']:.2f} veces por segundo"
        )
    return r


def main() -> int:
    parser = argparse.ArgumentParser(description="Pruebas de imitación del MLP y el árbol.")
    parser.add_argument("--quieto", type=float, default=90, help="segundos quieto (60 a 120)")
    args = parser.parse_args()

    pruebas = [
        (
            f"15 s moviéndote + {args.quieto:.0f} s quieto -> el modelo no se mueve (4 sesiones distintas)",
            lambda: test_moverse_15s_y_quedarse_quieto_el_modelo_no_se_mueve(args.quieto),
        ),
        ("Control: siempre a la izquierda -> el modelo va a la izquierda",
         test_control_si_vas_a_la_izquierda_el_modelo_va_a_la_izquierda),
        ("Control: siempre moviéndote -> el modelo se mueve",
         test_control_si_te_mueves_el_modelo_se_mueve),
        ("Das vueltas -> el modelo no tiembla (no va y viene entre dos direcciones)",
         test_si_das_vueltas_el_modelo_no_tiembla),
    ]
    fallos = 0
    for nombre, prueba in pruebas:
        print(f"\n▶ {nombre}")
        try:
            r = prueba()
            estado = "OK"
        except AssertionError as exc:
            r, estado = None, f"FALLÓ: {exc}"
            fallos += 1
        if r:
            print(f"   tú te moviste el {r['humano']['se_mueve']:.1%} de {r['humano']['fotogramas']} fotogramas")
            for tipo in ARCHIVOS_MODELO:
                print(f"   {tipo:<6} se movió el {r[tipo]['se_mueve']:.1%} del tiempo, temblor {r[tipo]['temblor_s']:.2f}/s")
        print(f"   {estado}")
    print("\nTodas las pruebas pasaron." if not fallos else f"\n{fallos} prueba(s) fallaron.")
    return 1 if fallos else 0


if __name__ == "__main__":
    raise SystemExit(main())
