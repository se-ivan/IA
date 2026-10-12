# Práctica 01 — Búsqueda A* y Acertijos de Espacio de Estados

**Fuente en IA.io:**
- *A\* — Arriero, coyote, cabra y maíz* (`https://ealcaraz85.github.io/IA.io/#orgc4bb8f9`)
- *Acertijos de IA: espacio de estados, lógica y poda* (`https://ealcaraz85.github.io/IA.io/#orgc3e0f3c`)

## Objetivo

Modelar problemas clásicos de Inteligencia Artificial como grafos de estados, aplicar **poda lógica** para descartar transiciones inválidas, implementar la búsqueda heurística **A\*** ($f(n) = g(n) + h(n)$) y compararla contra búsqueda no informada (**BFS**), optimización con dominancia y soluciones cerradas.

## Actividades incluidas

1. **A\* — Arriero, coyote, cabra y maíz:**
   - Representación de estados `[Izquierda | Derecha] + Bote` y poda desde `E0`.
   - Heurística admisible $h$ = piezas de `{L, C, M}` que aún faltan en la orilla derecha.
   - Traza paso a paso de `OPEN`, `g`, `h`, `f`, comparación A\* vs BFS y verificación de los 4 ejercicios de la Parte 7.
2. **El problema de los maridos celosos:** BFS con predicado de seguridad lógica (solución óptima en 9 viajes, explorando solo una fracción de los 128 estados brutos).
3. **El puente y la linterna:** Búsqueda de costo uniforme con poda por tiempo ($t \le 17$) y poda por dominancia (solución óptima en 17 minutos).
4. **Flavio Josefo:** Comparación de simulación $O(n^2)$, recurrencia $O(n)$ y fórmula cerrada $O(\log n)$ para $k=2$ ($n=7$ y el caso histórico $n=41$).

## Cómo ejecutar

```bash
cd "Inteligencia Artificial/Practicas/Practica 01 - Busqueda A Estrella y Acertijos"
../.venv/bin/python practica.py
```

## Salidas generadas

- `salidas/espacio_estados_arriero.png` — Diagrama del espacio de estados válidos y camino óptimo encontrado por A\*.
- `salidas/resumen.json` — Resultados verificados y métricas de nodos expandidos.
