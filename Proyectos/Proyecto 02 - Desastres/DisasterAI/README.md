# DisasterAI

Proyecto académico para clasificar visualmente escenas de desastres mediante CNN propias y estudiar secuencias de video con LSTM. Todo el procesamiento será local. No se usan YOLO, Detectron, ResNet, pesos preentrenados ni APIs externas de IA.

## Estado actual

- Estructura de proyecto y siete notebooks de trabajo creados.
- Dataset existente: `../Dataset/datasets/disasterview/` (formato RAW/COCO, conservar original).
- El dataset encontrado contiene cuatro clases de desastres (`flood`, `wildfire`, `tornado`, `earthquake`); el proyecto contempla seis clases. Faltan `tsunamis`, `sin_desastre` y los videos etiquetados.
- Hay una CNN mejorada entrenada (ver «Entrenamiento mejorado» al final).

## Entorno

Se recomienda Python 3.11 por compatibilidad amplia con TensorFlow. En macOS Apple Silicon, verificar la versión compatible de TensorFlow con el entorno antes de instalar.

```bash
cd "Inteligencia Artificial/Proyecto 02 - Desastres/DisasterAI"
python3.11 -m venv .venv311
source .venv311/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
jupyter lab
```

## Datos

Los datos originales están fuera de esta carpeta, en `../Dataset/` (DisasterView, MEDIC y el dataset propio), y no se modifican. Los scripts `src/preparar_*.py` los leen, separan train/val/test por video o por serie (para evitar fuga de datos) y guardan las imágenes ya reducidas en `cache/*.npz`. Los modelos quedan en `models/` y los resultados en `reports/`.

## Ruta de trabajo

1. `01_exploracion.ipynb`: inventariar fuentes, clases, dimensiones, etiquetas y división.
2. `02_cnn_original.ipynb`: reproducir línea base del profesor.
3. `03_cnn_mejorada.ipynb`: diseñar y entrenar una CNN propia.
4. `04_evaluacion.ipynb`: evaluar en test y documentar métricas.
5. `05_video.ipynb`: extracción e inferencia de fotogramas.
6. `06_lstm.ipynb`: entrenar una LSTM con secuencias de características.
7. `07_comparacion.ipynb`: comparar modelos bajo el mismo protocolo.

La interfaz web se deja para después de validar el modelo. Las detecciones son experimentales y no sustituyen sistemas oficiales de alerta.

## Primera corrida de entrenamiento

Se completó una corrida piloto de cinco épocas con una CNN propia y cuatro clases del conjunto DisasterView. La métrica de prueba fue 27.4% de accuracy y 0.211 de macro F1; el modelo aún no es confiable. Consulta `reports/entrenamiento_baseline.md` para resultados y limitaciones. El artefacto es `models/cnn_disasterview_baseline.keras`.

Para repetir el piloto en macOS Apple Silicon usando Python 3.11:

```bash
.venv311/bin/python src/train_baseline.py
```

## Entrenamiento mejorado (diciembre 2026)

Se reentrenó una CNN propia, desde cero, usando el split oficial por video del dataset (`split_manifest.json`), todas las imágenes, mixup, peso por video y TTA. Resultados en el conjunto de prueba oficial (119 videos que el modelo nunca vio):

| | Línea base | CNN mejorada |
|---|---|---|
| Exactitud por imagen | 27.6% | 66.6% |
| Exactitud por video | — | 81.5% |

Detalle, explicación de por qué no llega a 80–90% por imagen y qué datos faltan: `reports/entrenamiento_mejorado.md`. Modelo: `models/cnn_mejorada.keras`.

```bash
.venv311/bin/python src/preparar_datos.py   # una vez, crea cache/*.npz
.venv311/bin/python src/train_mejorado.py   # entrena y guarda models/cnn_mejorada.keras
.venv311/bin/python src/evaluar.py          # métricas en val y test
```

## Modelo de 6 clases y análisis de video (diciembre 2026)

- `src/analizar_video.py "video.mp4"`: divide un video en frames, detecta escenas, clasifica cada escena y detecta sismos por la vibración de la cámara. Genera CSV, línea de tiempo y video anotado. Ver `reports/analisis_video.md`.
- `models/cnn_6clases.keras`: terremoto, inundación, tornado/huracán, incendio, deslave y sin desastre. Se entrenó con DisasterView (dron) + MEDIC (fotos de calle). En fotos de calle sube de 47.7% a 66.9% (4 clases comunes) y saca 59.3% con 6 clases. En el video de prueba `sin nombre.mp4` acertó menos que el de 4 clases. Ver `reports/entrenamiento_6clases.md`.

## Modelo de 7 clases con el dataset propio (dic 2026)

Se afinó `cnn_6clases.keras` con el dataset adicional (`Dataset/dataset/`, 5 clases) y se agregó **tsunami**.
Modelo: `models/cnn_7clases.keras` (+ `.json` con las clases). Es el que usa `src/analizar_video.py` por defecto.

| Prueba | Antes | Ahora |
|---|---|---|
| Test del dataset propio (851 imágenes) | 43.4% | **76.4%** |
| Video `sin nombre.mp4`, por escena | 60% | **71%** |
| MEDIC test | 59.3% | 58.2% |
| DisasterView, por video | 81.5% | 79.0% |

Las 290 imágenes `revision_*` del dataset son frames del video de prueba y no se usan para entrenar.

```bash
.venv311/bin/python src/preparar_usuario.py   # separa train/val/test por serie, sin casi copias
.venv311/bin/python src/afinar_7clases.py     # unos 20-25 min en CPU
```

Detalles: `reports/entrenamiento_7clases.md`.

## Detección en tiempo real (diciembre 2026)

`src/tiempo_real.py` reproduce el video en una ventana y muestra encima lo que detecta mientras avanza: la etiqueta de la escena, y las barras de probabilidad de cada clase (barra = promedio de la escena, raya blanca = frame actual). El panel de vibración de la cámara está oculto; se ve con `--ver-vibracion`. Usa las mismas reglas que `analizar_video.py`, pero solo con lo que ya pasó, así que al empezar cada escena la etiqueta tarda unos segundos en estabilizarse. Con `sin nombre.mp4` da las mismas 13 escenas y etiquetas que `analizar_video.py`.

```bash
.venv311/bin/python src/tiempo_real.py "ruta/al/video.mp4"
.venv311/bin/python src/tiempo_real.py 0                                   # cámara de la computadora
.venv311/bin/python src/tiempo_real.py video.mp4 --guardar reports/en_vivo.mp4   # además lo graba (~120 MB por 2.5 min)
```

La clase deslave no aparece en la ventana (su probabilidad se reparte entre las demás); con `--con-deslave` se vuelve a mostrar.

Teclas: espacio = pausa, `d` / `a` (o flechas) = adelantar o regresar 5 s, `s` = captura en `reports/capturas/`, `q` o Esc = salir.

**Sismos (16 dic):** la escena se marca terremoto cuando en los últimos 2 s la mayoría (60%) de las mediciones tienen sacudida de cámara fuerte (≥ 10 px). Antes se pedían 3 s seguidos y, como en un sismo la imagen se barre por momentos, tardaba ~10 s en marcarlo; ahora lo marca ~1.7 s después de que empieza a temblar. Opciones: `--umbral-vibracion`, `--ventana-vibracion`, `--fraccion-vibracion` (igual en `analizar_video.py`).

`analizar_video.py` ya no necesita ffmpeg: si no está instalado, deja el mp4 que escribe OpenCV (se ve igual, solo pesa más).

## Organización del código (17 dic 2026)

Se reordenaron todos los scripts de `src/` para que sean más fáciles de leer, sin cambiar lo que hacen. Cada uno empieza con una sección **1. Configuración** donde están, con nombre y comentario, todos los valores que se pueden ajustar: tasas de aprendizaje, épocas, tamaño de lote, dropout, pesos por video, umbrales del video, etc. Después siguen las secciones de datos, modelo, entrenamiento, evaluación y guardado. Lo que comparten varios scripts (arquitectura de la CNN, aumentación, mixup, TTA, rutas, clases y umbrales del video) está en `src/comun.py` y `src/comun_modelo.py`. El mapa de los scripts está en `src/README.md`.

Se comprobó con la misma semilla que dan lo mismo que antes: `train_mejorado.py` y `train_6clases.py` dan pesos idénticos; `afinar_7clases.py`, `--continuar` y `train_baseline.py` dan las mismas métricas (sus pesos cambian en la cuarta cifra decimal, igual que entre dos corridas del código original); `evaluar.py` da las mismas métricas; los `preparar_*.py` generan los mismos `.npz`, y `analizar_video.py` y `tiempo_real.py` dan las mismas escenas, CSV, gráfica y video. Único cambio de comportamiento: en `analizar_video.py`, si una escena no tenía ningún frame clasificado, el respaldo usaba 4 clases fijas aunque el modelo tuviera 7; ahora usa las del modelo.

**Limpieza (17 dic):** se borraron el respaldo `src_antes_limpieza/`, las copias viejas del README, el experimento descartado de AIDER (`preparar_aider.py`, la opción `--extra` de `train_mejorado.py` y sus tablas; los números siguen en `reports/entrenamiento_mejorado.md`), las carpetas vacías de la plantilla (`datasets/`, `frontend/`, `reports/figures/`), `models/classes.json` (no lo usaba ningún script) y los archivos temporales de `cache/` que se usaron para subir las imágenes al servidor de entrenamiento. Después de quitar `--extra`, `train_mejorado.py` sigue dando pesos idénticos.
