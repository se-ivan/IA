> Versión histórica. Para ejecutar la cámara actual, consulta [README.md](README.md).

# Proyecto 3 — Detección y Clasificación de Rostros con CNN desde cero

Proyecto académico de visión por computadora basado en **Apuntes de Inteligencia Artificial** (`eAlcaraz85/IA.io`) y el flujo del notebook de clase `CNN.ipynb`. Combina detección clásica de rostros con **Haar Cascade (Viola–Jones)** y una **Red Neuronal Convolucional (CNN) construida desde cero** en TensorFlow/Keras (sin pesos preentrenados ni transfer learning).

## Clases configuradas (4 personas + rechazo `desconocido`)

| Carpeta | Clase mostrada | Uso |
|---|---|---|
| `erick_autos_caa` | Erick Autos CAA | `@ErickAutosCAA` |
| `majo_blasquezz` | Majo Blasquezz | `@MajoBlasquezz` |
| `miamigodinero` | Mi Amigo Dinero | `@miamigodinero` |
| `new3sc` | New3SC | `@new3sc` |
| `desconocido` | No reconocido | Rechazo *open-set* (700 personas distintas de LFW + 7 creadores modernos ajenos) |

> **Uso estrictamente académico y local:** los videos, recortes faciales, modelos y salidas de prueba están excluidos de Git (`.gitignore`) para no redistribuir material de terceros.

## Cómo funciona el pipeline

1. **Extracción y limpieza facial (`src/extract_faces.py`):**
   - Muestrea fotogramas de cada video (`--sample-seconds 0.35`, máximo 120 rostros por video).
   - Detecta el rostro frontal dominante con `haarcascade_frontalface_alt2.xml` (`minNeighbors=7`, tamaño mínimo `72×72`), valida presencia de ojos con `haarcascade_eye_tree_eyeglasses.xml` (compatible con lentes) y filtra recortes borrosos mediante varianza Laplaciana.
   - Guarda recortes cuadrados `96×96` RGB en `data/faces/<clase>/<video_id>/`, genera `data/faces/metadata.csv` y una hoja de contacto visual en `reports/dataset_samples.png`.

2. **Arquitectura CNN desde cero (`src/cnn_model.py`):**
   - Entrada: `96×96×3` RGB + normalización `Rescaling(1/255)` (equivalente a `X / 255.` en `CNN.ipynb`).
   - Aumento de datos solo en entrenamiento: `RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomContrast` y `RandomBrightness`.
   - **4 bloques convolucionales progresivos** (`48 → 96 → 160 → 256` filtros): `Conv2D(3×3, padding='same', L2=1e-4)` → `BatchNormalization(momentum=0.9)` → `LeakyReLU(0.1)` → `MaxPooling2D(2×2)`.
   - Cabeza clasificadora: `GlobalAveragePooling2D` → `Dropout(0.35)` → `Dense(160) + LeakyReLU(0.1)` → `Dropout(0.40)` → `Dense(5, activation='softmax')`.
   - **Parámetros totales:** 593,813 (2.27 MB), todos inicializados aleatoriamente desde cero.
   - Nota de diseño: no se coloca `Dropout` antes de `BatchNormalization` para evitar el desplazamiento de varianza (*variance shift*) entre entrenamiento e inferencia.

3. **Entrenamiento sin fuga de datos (`src/train_cnn.py`):**
   - Separa **videos completos** en `train / val / test` (estratificado por clase), garantizando que ningún fotograma de un video de prueba se haya visto durante el entrenamiento.
   - Pondera muestras por clase y por video para balancear clips de distinta duración.
   - Compila con `Adam(1e-3)` y `CategoricalCrossentropy(label_smoothing=0.05)`, con `ModelCheckpoint`, `ReduceLROnPlateau` y `EarlyStopping`.
   - Genera métricas (`reports/evaluation.json`, `reports/split_manifest.json`, `reports/training_history.csv`) y 4 gráficas:
     - `reports/training_curves.png` (exactitud y pérdida train/val)
     - `reports/confusion_matrix.png` (matriz de confusión en prueba)
     - `reports/correct_predictions.png` y `reports/incorrect_predictions.png` (cuadrículas 3×3 al estilo `CNN.ipynb`)

4. **Inferencia en video, cámara web o imágenes (`src/predict_video.py`, `src/predict_image.py`):**
   - Aplica el mismo detector Haar + verificación de ojos + recorte cuadrado `96×96` y clasifica cada rostro con la CNN entrenada.
   - Por debajo del umbral `--min-confidence` (por defecto `0.60`), etiqueta **No identificado**.

## Resultados obtenidos (conjunto de prueba: 21 grupos/videos no vistos, 1,380 rostros)

- **Dataset extraído:** 80 clips de las 4 personas (20 por persona) + 1,738 rostros de rechazo (`desconocido`: 1,000 personas de LFW + 16 creadores modernos + 120 fondos sin rostro) → **6,141 recortes faciales limpios** (`69` videos/grupos en `train`, `16` en `val`, `21` en `test`).
- **Exactitud global por fotograma (5 clases, test):** **94.28%** (`Macro F1: 0.9411`, `Test loss: 0.4836`).
- **Exactitud por video en las 4 personas conocidas:** **16/16 (100.0%)** en videos nunca vistos (`99–100%` estable sin parpadeos en `realtime_camera.py`).
- **Precisión entre las 4 personas conocidas a distancia (`32–40 px` + brillo de pantalla):** **100.0%** de precisión sobre los rostros reconocidos (`79–85%` de cobertura a `32–40 px`), con **95.9%** de rechazo sobre 293 rostros desconocidos en perfil *Normal* (y mayor rechazo en perfil *Estricto* `[2]`).

| Clase | Precision | Recall | F1-score | Soporte (frames test) |
|---|---:|---:|---:|---:|
| Erick Autos CAA | 0.85 | 1.00 | 0.92 | 218 |
| Majo Blasquezz | 0.98 | 0.96 | 0.97 | 340 |
| Mi Amigo Dinero | 0.99 | 0.96 | 0.98 | 339 |
| New3SC | 0.95 | 0.98 | 0.96 | 190 |
| No reconocido (`desconocido`) | 0.91 | 0.84 | 0.87 | 293 |

## Entorno y comandos

```bash
cd "Inteligencia Artificial/Proyecto 03 - Clasificación de rostros/FaceCNN"
source .venv/bin/activate
```

Si necesitas recrear el entorno virtual desde cero (Python 3.11):

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 1. Extraer rostros de videos locales
```bash
python src/extract_faces.py --clean --sample-seconds 0.35 --max-faces-per-video 120
```

### 2. Entrenar la CNN y generar gráficas
```bash
python src/train_cnn.py --epochs 45 --batch-size 32
```

### 3. Cámara en tiempo real (reconoce persona o dice "Nadie reconocido")
```bash
# Modo visual en pantalla (perfil Normal: balanceado y anti-parpadeo)
.venv/bin/python src/realtime_camera.py

# Si quieres apuntar un celular/video desde más lejos desde el inicio:
.venv/bin/python src/realtime_camera.py --perfil lejos
```
Controles en vivo dentro de la ventana:
- `[1]` Perfil **Normal** (umbral `72%`, retención `1.8 s`, rostro mínimo `34 px`)
- `[2]` Perfil **Estricto** (umbral `82%`, `8` votos, mínimos falsos positivos)
- `[3]` Perfil **Lejos/Pantalla** (umbral `62%`, retención `2.2 s`, rostro mínimo `28 px`)
- `[+]` / `[-]` ajustar umbral de confianza en pasos de 5%
- `[H]` cambiar tiempo de retención anti-parpadeo (`1.0 s`, `1.8 s`, `2.5 s`, `3.5 s`)
- `[E]` filtro de ojos (solo caras grandes), `[U]` recuadro gris en desconocidos, `[Q]` o `ESC` salir.

### 4. Probar en un video local (exportar MP4 anotado + CSV)
```bash
python src/predict_video.py data/videos/new3sc/new3sc_04_zyaFnxR9kBs.mp4 \
  --output outputs/demo_new3sc.mp4 --preview-image outputs/preview_new3sc.png
```

### 5. Probar en imágenes individuales
```bash
python src/predict_image.py ruta/a/foto.jpg
# Si la imagen ya es un recorte facial 96x96:
python src/predict_image.py --already-cropped data/faces/erick_autos_caa/<video_id>/frame_00000010.jpg
```

### 5. Notebook interactivo
También está disponible [notebooks/FaceCNN_Entrenamiento.ipynb](notebooks/FaceCNN_Entrenamiento.ipynb) siguiendo el mismo esquema paso a paso de `CNN.ipynb`.

## Estructura del proyecto

- `src/cnn_model.py`: definición de la CNN desde cero.
- `src/extract_faces.py`: extracción de fotogramas y rostros con Haar Cascade + filtro de ojos y nitidez.
- `src/prepare_unknown_faces.py`: preparación de la clase `desconocido` (LFW + clips modernos).
- `src/train_cnn.py`: división por video, entrenamiento, cálculo de centroides de embeddings, evaluación y gráficas.
- `src/realtime_camera.py`: reconocimiento en vivo desde la cámara con triple compuerta anti-falsos positivos, suavizado temporal.
- `src/predict_video.py`: detección y clasificación en video local (exporta MP4 + CSV).
- `src/predict_image.py`: inferencia sobre imágenes individuales.
- `src/labels.json`: catálogo de clases y nombres visibles.
- `notebooks/FaceCNN_Entrenamiento.ipynb`: versión en notebook para clase.
- `models/`: modelo guardado (`face_classifier.keras`) y configuración (`class_names.json`).
- `reports/`: métricas (`evaluation.json`, `split_manifest.json`, `training_history.csv`) y gráficas PNG.
- `outputs/`: videos anotados de demostración, CSV de predicciones y vistas previas.

## Mejora v2: consistencia y blanco y negro (dic 2026)

**Problema:** el modelo anterior acertaba 94% en test, pero solo **52% en blanco y negro**, 41% con bajo contraste y 27% en B/N oscuro. Con las compuertas de la cámara activadas, en B/N solo aceptaba al **15%** de los rostros conocidos. La causa: casi no había rostros en gris (0–4% por clase) y cada creador aparece siempre con la misma luz y gradación de color, así que la red aprendía "el color del video" en lugar de la cara.

**Cambios:**
- `src/aumentos.py`: aumento de datos en `tf.data`. Al 50% de las imágenes se le aplica la cadena fuerte (brillo, contraste, saturación, tono, balance de blancos, gamma, desenfoque, baja resolución, ruido, JPEG y oclusión) y al otro 50% solo encuadre, espejo y rotación. A cualquier imagen se le puede aplicar **blanco y negro (30%)**. Si se aplica todo a todas las imágenes, la red no logra arrancar a aprender.
- `src/cnn_model.py`: 2 convoluciones por bloque (32→64→128→256), ~1.2 M parámetros, sigue siendo desde cero. El aumento ya no está dentro del modelo; la entrada sigue siendo RGB 0–255 de 96×96.
- `src/train_cnn.py`: mixup (`--mixup 0.2`), `--p-gray`, `--split-manifest` (reutiliza una división para comparar modelos de forma justa), exactitud con TTA y en B/N, y centroides con TTA.
- `predict_image.py`, `predict_video.py` y `realtime_camera.py`: **TTA con espejo** (promedia el rostro y su reflejo, con menos parpadeo de etiquetas).
- `src/evaluar_robustez.py`: exactitud en test con 12 condiciones (B/N, oscuro, sobreexpuesto, borroso, 32 px, JPEG, ruido, encuadre…).

**Resultados (los mismos 21 videos de test, 1,380 rostros):**

| Condición | Modelo anterior | v2 |
|---|---:|---:|
| Original | 94.0% | 95.5% |
| Blanco y negro | 52.1% | 95.4% |
| Bajo contraste | 41.4% | 95.5% |
| Luz cálida | 67.6% | 95.8% |
| Sobreexpuesto | 67.8% | 95.4% |
| B/N + oscuro | 27.4% | 94.6% |
| Por video | 95.2% | 100% (21/21) |

Con las compuertas de la cámara (conf ≥ 0.72, margen ≥ 0.25, similitudes ≥ 0.78/0.74), el modelo acepta correctamente al 96.4% de los rostros conocidos en color y al 96.0% en B/N (antes 91.3% y 15.0%), y rechaza al 99.7% de los desconocidos (antes 95.9%).

Respaldo del modelo anterior: `models/face_classifier_anterior.keras`, `models/class_names_anterior.json`, `reports/anterior/` y `README_anterior.md`.

```bash
python src/train_cnn.py --epochs 80 --batch-size 32        # ~45 s/época en CPU
python src/evaluar_robustez.py                              # tabla de robustez -> reports/robustez.json
```
