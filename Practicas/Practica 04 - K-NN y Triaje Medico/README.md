# Práctica 04 — K-Vecinos Más Cercanos (k-NN) y Triaje Médico

**Fuente en IA.io:**
- *K-Vecinos Más Cercanos (k-NN) y Distancia Euclidiana* (`https://ealcaraz85.github.io/IA.io/#org85446bf`)
- *Aprendizaje automático con casos aplicados — Caso 1: k-NN (triaje de diabetes)* (`https://ealcaraz85.github.io/IA.io/#org1b54a4f`)

## Objetivo

Implementar **k-NN desde cero** usando distancia euclidiana, aplicarlo al caso clínico de **triaje de diabetes**, comprobar el impacto crítico del **escalado de variables (`StandardScaler`)** y seleccionar el hiperparámetro $k$ mediante validación cruzada 5-fold.

## Actividades incluidas

1. **k-NN desde cero (NumPy):** Cálculo explícito de distancias euclidianas $d(A, B) = \sqrt{\sum (a_i - b_i)^2}$ y votación mayoritaria, verificando equivalencia exacta con `KNeighborsClassifier`.
2. **Caso clínico — Triaje de diabetes:** Dataset de 300 pacientes (`glucosa`, `imc`, `edad` → `alto_riesgo`), partición estratificada y predicción del paciente de ejemplo (`glucosa=142, imc=31.5, edad=55`).
3. **Trampa de escalado (EDA antes de k-NN):** Comparación directa entre entrenar sin escalar vs `Pipeline(StandardScaler, KNeighborsClassifier)` al incluir una variable en escala de miles (`pasos_diarios`).
4. **Selección de $k$:** Barrido de $k \in \{1, 3, 5, 7, 9, 11, 15\}$ con validación cruzada 5-fold (F1-Score) y visualización de fronteras de decisión para $k=1$ vs $k=9$.

## Cómo ejecutar

```bash
cd "Inteligencia Artificial/Practicas/Practica 04 - K-NN y Triaje Medico"
../.venv/bin/python practica.py
```

## Salidas generadas

- `salidas/knn_barrido_k_y_escalado.png` — Curva F1 (CV) vs $k$ y comparativa sin/con `StandardScaler`.
- `salidas/frontera_knn_2d.png` — Fronteras de decisión (glucosa vs IMC) para $k=1$ (sobreajuste local) y $k=9$ (suavizada).
- `salidas/resumen.json` — Métricas, distancias y predicciones verificadas.
