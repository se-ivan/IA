"""
Ejecuta y verifica las 10 prácticas de Inteligencia Artificial (basadas en IA.io).

Uso:
    ./.venv/bin/python ejecutar_todas.py
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def main() -> int:
    practicas = sorted(BASE_DIR.glob("Practica [0-9][0-9] - */practica.py"))
    if len(practicas) != 10:
        print(f"Advertencia: se encontraron {len(practicas)} prácticas (se esperaban 10).")

    print("=" * 78)
    print(f"EJECUTANDO {len(practicas)} PRÁCTICAS DE INTELIGENCIA ARTIFICIAL")
    print("=" * 78)

    resultados = []
    fallos = 0

    for script in practicas:
        carpeta = script.parent
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(carpeta),
            capture_output=True,
            text=True,
        )
        dt = time.perf_counter() - t0
        salidas_dir = carpeta / "salidas"
        pngs = sorted(salidas_dir.glob("*.png")) if salidas_dir.is_dir() else []
        resumen = salidas_dir / "resumen.json"
        ok = proc.returncode == 0 and resumen.is_file() and len(pngs) >= 1

        estado = "OK" if ok else "ERROR"
        if not ok:
            fallos += 1

        resultados.append((carpeta.name, estado, dt, len(pngs), resumen.is_file()))
        print(
            f"[{estado:5s}] {carpeta.name:50s} | {dt:5.2f}s | "
            f"PNGs={len(pngs)} | resumen={'sí' if resumen.is_file() else 'no'}"
        )
        if not ok:
            print("  --- STDOUT ---")
            print(proc.stdout[-800:])
            print("  --- STDERR ---")
            print(proc.stderr[-800:])

    print("=" * 78)
    print(f"Total: {len(practicas) - fallos}/{len(practicas)} prácticas exitosas.")
    print("=" * 78)
    return 0 if fallos == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
