# Práctica 05 — Random Forest: Predicción de Abandono (Churn) y Regresión de Gasto

**Fuente en IA.io:**
- *Random Forest* (`https://ealcaraz85.github.io/IA.io/#orgfc7ab45`) — Secciones 8, 9 y 13 (*Ejercicios*)

## Objetivo

Aplicar **Random Forest** (bagging + aleatorización de atributos) en clasificación binaria y regresión tabular, evaluar estimación **Out-Of-Bag (OOB)**, importancia de variables, calibración de umbrales y resolver los experimentos de hiperparámetros planteados en la Sección 13.

## Actividades incluidas

1. **Caso aplicado de clasificación (Churn):** Dataset sintético de 1,000 suscripciones (`meses`, `horas_mes`, `tickets_soporte`, `precio_plan`, `usa_app`), evaluación con matriz de confusión, ROC-AUC, OOB score e importancia de variables.
2. **Calibración de umbral:** Análisis del compromiso Precision / Recall en umbrales $0.30, 0.50$ y $0.70$.
3. **Variante de regresión (`RandomForestRegressor`):** Estimación de gasto mensual del cliente con métricas **MAE** y **$R^2$**.
4. **Ejercicios de la Sección 13:**
   - Comparar `n_estimators = 10` vs `400` en ROC-AUC y tiempo de cómputo.
   - Comparar `max_depth = 3` vs `30` en accuracy de entrenamiento y prueba (brecha de sobreajuste).
   - Evaluar el efecto de omitir `class_weight="balanced"` sobre el Recall de la clase positiva (en escenario desbalanceado).

## Cómo ejecutar

```bash
cd "Inteligencia Artificial/Practicas/Practica 05 - Random Forest Churn y Gasto"
../.venv/bin/python practica.py
```

## Salidas generadas

- `salidas/importancias_y_umbrales.png` — Importancia de variables y efecto del umbral de decisión.
- `salidas/ejercicios_random_forest.png` — Resultados visuales de los 3 ejercicios de la Sección 13 y regresión de gasto.
- `salidas/resumen.json` — Métricas completas de clasificación, regresión y experimentos.
