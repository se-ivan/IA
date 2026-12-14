# Prácticas de Inteligencia Artificial (basadas en IA.io)

Colección de **10 actividades prácticas** seleccionadas de temas distintos de los apuntes del curso [Apuntes de Inteligencia Artificial (`ealcaraz85.github.io/IA.io`)](https://ealcaraz85.github.io/IA.io/).

Cada práctica es autocontenida, reproducible, incluye su propio `README.md`, script `practica.py` y guarda gráficas (`.png`) y resultados verificados (`resumen.json`) en `salidas/`.

## Catálogo de las 10 prácticas

| # | Carpeta | Tema distinto en IA.io | Actividades principales |
|---|---|---|---|
| 01 | [Practica 01 - Busqueda A Estrella y Acertijos](Practica%2001%20-%20Busqueda%20A%20Estrella%20y%20Acertijos/) | Búsqueda heurística, espacio de estados y poda | A\* (*Arriero, coyote, cabra y maíz*), *Maridos celosos* (BFS + poda), *Puente y linterna* (17 min) y *Flavio Josefo* ($n=7, n=41$). |
| 02 | [Practica 02 - Descenso por Gradiente](Practica%2002%20-%20Descenso%20por%20Gradiente/) | Optimización numérica | Parábola y sensibilidad de $\alpha$, regresión lineal (Batch, SGD y Mini-batch vs OLS), regresión logística, superficie MSE y Ejercicios guiados A, B y C. |
| 03 | [Practica 03 - Arboles de Decision e Indice de Gini](Practica%2003%20-%20Arboles%20de%20Decision%20e%20Indice%20de%20Gini/) | Árboles de decisión e impureza de Gini | Cálculo manual de Gini, clasificación en Iris, análisis de sobreajuste por `max_depth` y ejemplo 2D tipo dataset Phaser. |
| 04 | [Practica 04 - K-NN y Triaje Medico](Practica%2004%20-%20K-NN%20y%20Triaje%20Medico/) | Aprendizaje basado en instancias (k-NN) | k-NN desde cero con distancia euclidiana, triaje de diabetes, trampa del escalado (`StandardScaler`) y selección de $k$ por CV 5-fold. |
| 05 | [Practica 05 - Random Forest Churn y Gasto](Practica%2005%20-%20Random%20Forest%20Churn%20y%20Gasto/) | Ensambles y Bagging (Random Forest) | Predicción de abandono (*churn*) con OOB e importancias, calibración de umbral, regresión de gasto y Ejercicios de la Sección 13. |
| 06 | [Practica 06 - Metricas de Evaluacion ML](Practica%2006%20-%20Metricas%20de%20Evaluacion%20ML/) | Evaluación de modelos de ML | Métricas manuales vs `scikit-learn` (F1, Especificidad, MCC), 3 escenarios del juego, clases desbalanceadas 90/10, curvas ROC/PR y Ejercicios 1–3. |
| 07 | [Practica 07 - ML en Rumores y Bots](Practica%2007%20-%20ML%20en%20Rumores%20y%20Bots/) | Pipeline multi-modelo de ML clásico | Cadena completa: Similitud coseno + *timeline*, k-NN (bot/humano), árbol de protocolo de acción y regresión lineal múltiple de alcance. |
| 08 | [Practica 08 - PLN Corpus NLTK Texto y PDF](Practica%2008%20-%20PLN%20Corpus%20NLTK%20Texto%20y%20PDF/) | Procesamiento de Lenguaje Natural (PLN) | Corpus en disco `.txt` (`PlaintextCorpusReader`) y `.pdf` (`pypdf`), limpieza con stopwords en español, `FreqDist`, bigramas y Naive Bayes. |
| 09 | [Practica 09 - Vision por Color OpenCV](Practica%2009%20-%20Vision%20por%20Color%20OpenCV/) | Visión por computadora (OpenCV) | Segmentación HSV (verde, azul, rojo), erosión/dilatación, contornos, seguimiento de trayectoria en 20 cuadros y modo opcional `--camara`. |
| 10 | [Practica 10 - Transformers y Atencion en NumPy](Practica%2010%20-%20Transformers%20y%20Atencion%20en%20NumPy/) | Mecanismo de atención y Transformers | *Scaled Dot-Product Attention*, máscara causal y de *padding*, *Multi-Head Attention*, palabra ambigua (`BANCO`) y efecto de escalar por $\sqrt{d_k}$. |

## Ejecución rápida

El entorno virtual compartido `.venv` ya incluye todas las dependencias de [`requirements.txt`](requirements.txt).

```bash
cd "Inteligencia Artificial/Practicas"

# Ejecutar y verificar las 10 prácticas automáticamente
./.venv/bin/python ejecutar_todas.py

# O ejecutar una práctica individual
cd "Practica 10 - Transformers y Atencion en NumPy"
../.venv/bin/python practica.py
```

Si necesitas recrear el entorno virtual desde cero:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
```
