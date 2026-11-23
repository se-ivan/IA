# Práctica 07 — ML Clásico en Rumores y Bots (Pipeline de 4 Modelos)

**Fuente en IA.io:**
- *Cómo usar ML clásico en rumores y bots (caso práctico)* (`https://ealcaraz85.github.io/IA.io/#org2174208`)

## Objetivo

Encadenar cuatro técnicas clásicas de aprendizaje automático para investigar y contener la propagación de un rumor en redes del campus: **similitud coseno**, **k-NN**, **árbol de decisión** y **regresión lineal múltiple**.

## Actividades incluidas

1. **Similitud coseno (detección de clones y mismo hilo):** Reproducción exacta del mini-caso (`@ana`, `@bruno`, `@carla`, `@botx07`) verificando $\cos(T1, T4) = 1.0$, $\cos(T1, T2) \approx 0.945$ y $\cos(T1, T3) = 0.0$, combinado con línea de tiempo (*timeline*) para identificar el origen.
2. **k-NN (clasificación bot vs humano):** Distancias euclidianas del mini-caso (`H1, H2, B1, B2` vs cuenta sospechosa `N=(38, 0.88, 1.5)`) y buena práctica de escalado con `StandardScaler`.
3. **Árbol de decisión (protocolo de acción):** Reglas interpretables (`ignora`, `amplifica_leve`, `amplifica_inf`, `amplifica_masa`) aplicadas a nuevos perfiles.
4. **Regresión lineal múltiple (estimación de alcance):** Modelo $\widehat{\text{alcance}} = \beta_0 + \beta_1 \cdot \text{minutos} + \beta_2 \cdot \text{bots}$ y simulación a 60 minutos con 0, 5 y 10 bots activos.
5. **Pipeline encadenado de extremo a extremo:** Evaluación automática de publicaciones entrantes combinando las 4 etapas.

## Cómo ejecutar

```bash
cd "Inteligencia Artificial/Practicas/Practica 07 - ML en Rumores y Bots"
../.venv/bin/python practica.py
```

## Salidas generadas

- `salidas/pipeline_rumores_bots.png` — Mapa de calor de similitud coseno, clasificación k-NN de cuentas y proyección de alcance del rumor según cantidad de bots.
- `salidas/resumen.json` — Matrices, distancias, reglas del árbol, coeficientes $\beta$ y decisiones del pipeline.
