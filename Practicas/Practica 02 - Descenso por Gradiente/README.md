# Práctica 02 — Descenso por Gradiente: Teoría y Casos Prácticos

**Fuente en IA.io:**
- *Descenso por Gradiente: Teoría y Casos Prácticos* (`https://ealcaraz85.github.io/IA.io/#org2da32fa`)

## Objetivo

Implementar desde cero el algoritmo de **Descenso por Gradiente** ($\theta \leftarrow \theta - \alpha \nabla L$) sobre funciones cuadráticas, regresión lineal (Batch, SGD y Mini-batch) y regresión logística, analizando la sensibilidad al *learning rate* ($\alpha$) y resolviendo los ejercicios guiados A, B y C del curso.

## Actividades incluidas

1. **Caso práctico 1 y 2:** Minimización de $f(w) = w^2$ desde $w_0 = 4$ comparando $\alpha \in \{0.001, 0.1, 1.0\}$.
2. **Caso práctico 3 + Batch vs SGD vs Mini-batch:** Ajuste de precios de pizzas ($x = [6, 8, 10, 12, 14]$, $y = [7, 9, 13, 15, 17]$) y comparación contra mínimos cuadrados exactos (`LinearRegression`).
3. **Caso práctico 4:** Regresión logística con función sigmoide y entropía cruzada binaria (horas de estudio vs aprobación).
4. **Caso práctico 5:** Superficie de error MSE en $(m, b)$ con curvas de nivel y descenso del error época a época.
5. **Ejercicios guiados A, B y C:**
   - **A:** $f(w) = (w - 3)^2$ desde $w_0 = 0, \alpha = 0.1 \to w \to 3$.
   - **B:** Detectar $\alpha = 1.5$ divergente en $f(w) = w^2$.
   - **C:** Ajustar $y = 2x$ con $x = [1, 2, 3], y = [2, 4, 6]$ desde $m = 0, b = 0$.

## Cómo ejecutar

```bash
cd "Inteligencia Artificial/Practicas/Practica 02 - Descenso por Gradiente"
../.venv/bin/python practica.py
```

## Salidas generadas

- `salidas/learning_rates.png` — Efecto de $\alpha$ en la convergencia/oscilación/divergencia.
- `salidas/superficie_mse_y_recta.png` — Curvas de nivel MSE, trayectoria de optimización y recta ajustada.
- `salidas/regresion_logistica_sigmoide.png` — Curva sigmoide aprendida y probabilidades de aprobación.
- `salidas/resumen.json` — Parámetros aprendidos y resultados de los ejercicios A, B y C.
