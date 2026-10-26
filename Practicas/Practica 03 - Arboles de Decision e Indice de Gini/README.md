# Práctica 03 — Árboles de Decisión e Índice de Gini

**Fuente en IA.io:**
- *Árboles de decisión — práctica (scikit-learn, Iris, Gini, Phaser)* (`https://ealcaraz85.github.io/IA.io/#orgbfaf661`)

## Objetivo

Comprender y calcular manualmente el **Índice de Gini** ($1 - \sum p_i^2$), entrenar e interpretar un árbol de decisión en **Iris**, estudiar el sobreajuste en función de `max_depth` y replicar la práctica del **dataset tipo Phaser** (decisión binaria de salto con 2 características).

## Actividades incluidas

1. **Índice de Gini desde cero:** Verificación de los 3 casos del apunte (nodo puro `100/0`, mixto `50/50`, desbalanceado `90/10`) y del nodo raíz de Iris (`[50, 50, 50]` → `Gini = 0.667`) con ganancia por división (`petal width <= 0.8`).
2. **Clasificación en Iris:** División 70/30, extracción de reglas textuales (`export_text`), exactitud, reporte de clasificación, matriz de confusión y diagrama visual del árbol.
3. **Sobreajuste y poda (`max_depth`):** Comparación de exactitud en entrenamiento, prueba y validación cruzada (5-fold) para profundidades 1 a 10.
4. **Ejemplo con dataset tipo Phaser (`datos/phaser_sintetico.csv`):** Entrenamiento, métricas y mapa 2D de fronteras de decisión alineadas a los ejes.

## Cómo ejecutar

```bash
cd "Inteligencia Artificial/Practicas/Practica 03 - Arboles de Decision e Indice de Gini"
../.venv/bin/python practica.py
```

## Salidas generadas

- `datos/phaser_sintetico.csv` — Dataset reproducible de 2 características y acción binaria (`salto`).
- `salidas/arbol_iris.png` — Árbol de decisión entrenado sobre Iris con valores de Gini por nodo.
- `salidas/profundidad_vs_overfitting.png` — Curva de sesgo/varianza según `max_depth`.
- `salidas/frontera_decision_phaser.png` — Fronteras rectangulares del árbol en el dataset Phaser.
- `salidas/resumen.json` — Métricas y cálculos de Gini verificados.
