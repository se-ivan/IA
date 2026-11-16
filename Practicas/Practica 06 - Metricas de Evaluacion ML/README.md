# Práctica 06 — Métricas de Evaluación para Machine Learning

**Fuente en IA.io:**
- *Métricas de Evaluación para Machine Learning* (`https://ealcaraz85.github.io/IA.io/#org2921936`)

## Objetivo

Implementar y verificar desde cero las métricas fundamentales de clasificación (**Accuracy, Precision, Recall, F1-Score, Especificidad y MCC**), comparar modelos en escenarios de riesgo asimétrico (como el juego de salto), construir curvas **ROC-AUC** y **Precision-Recall** en clases desbalanceadas y resolver los 3 ejercicios prácticos del tema.

## Actividades incluidas

1. **Cálculo desde cero vs `scikit-learn`:** Verificación exacta de `TP, TN, FP, FN`, Accuracy, Precision, Recall, F1, Especificidad y **Matthews Correlation Coefficient (MCC)**.
2. **Escenarios del juego de salto:** Comparativa completa de los tres modelos del apunte (*Conservador*, *Agresivo*, *Balanceado*) más el ejemplo base (`TP=15, TN=70, FP=10, FN=5`).
3. **Clases desbalanceadas (90% / 10%) y curvas ROC / PR:** Comparación entre un clasificador trivial (90% Accuracy, 0% Recall, MCC=0) y una red neuronal `MLPClassifier`, mostrando curvas ROC-AUC, Precision-Recall y el efecto de bajar el umbral de `0.5` a `0.3` (Ejercicio 3).
4. **Ejercicios prácticos 1, 2 y 3:** Verificación automática de la matriz `TN=60, FP=20, FN=10, TP=10` y análisis de mejora de Recall.

## Cómo ejecutar

```bash
cd "Inteligencia Artificial/Practicas/Practica 06 - Metricas de Evaluacion ML"
../.venv/bin/python practica.py
```

## Salidas generadas

- `salidas/escenarios_y_matrices.png` — Matrices de confusión y comparativa de métricas de los 3 escenarios del juego.
- `salidas/curvas_roc_pr_y_umbral.png` — Curva ROC, curva Precision-Recall y barrido de umbral sobre el MLP en datos desbalanceados.
- `salidas/resumen.json` — Tablas de métricas y soluciones verificadas de los ejercicios.
