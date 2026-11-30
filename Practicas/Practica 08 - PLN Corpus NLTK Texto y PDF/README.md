# Práctica 08 — Procesamiento de Lenguaje Natural con NLTK (Corpus TXT y PDF)

**Fuente en IA.io:**
- *NLTK — Cargar un corpus desde archivos de texto y PDF* (`https://ealcaraz85.github.io/IA.io/#orgc4cd8f8`)
- *NLTK paso a paso — Análisis del corpus «no todos pueden votar»* (`https://ealcaraz85.github.io/IA.io/#org074a7ef`)

## Objetivo

Construir y analizar un corpus de documentos en disco en español combinando archivos `.txt` (leídos con `PlaintextCorpusReader`) y archivos `.pdf` (extraídos con `pypdf`), ejecutar el pipeline clásico de limpieza de NLTK y entrenar un clasificador temático **Naive Bayes**.

## Actividades incluidas

1. **Generación del corpus en disco:** Creación automática de documentos `.txt` en `corpus/txt/` y `.pdf` reales en `corpus/pdf/` sobre los dos ejes del curso (*encuesta/voto en el campus* e *Inteligencia Artificial / ML*).
2. **Carga de `.txt` con `PlaintextCorpusReader`:** Conteo de palabras y oraciones por documento.
3. **Extracción de texto de `.pdf` con `pypdf`:** Lectura página por página y unificación de `TXT + PDF` en un solo corpus lógico.
4. **Limpieza y análisis con NLTK:** Tokenización en español (`word_tokenize`), eliminación de *stopwords* conservando `"no"` (`STOP.discard("no")`), `FreqDist` global y por documento, y extracción de **bigramas** más frecuentes.
5. **Clasificación temática con Naive Bayes:** Entrenamiento de `NaiveBayesClassifier`, inspección de `most_informative_features` y clasificación de frases nuevas (incluyendo *"no me deja votar en la encuesta del campus"*).

## Cómo ejecutar

```bash
cd "Inteligencia Artificial/Practicas/Practica 08 - PLN Corpus NLTK Texto y PDF"
../.venv/bin/python practica.py
```

## Salidas generadas

- `corpus/txt/*.txt` y `corpus/pdf/*.pdf` — Corpus reproducible en disco.
- `salidas/frecuencias_y_bigramas_nltk.png` — Gráfica de palabras y bigramas más frecuentes del corpus unificado.
- `salidas/resumen.json` — Estadísticas del corpus, top palabras, top bigramas y predicciones de Naive Bayes.
