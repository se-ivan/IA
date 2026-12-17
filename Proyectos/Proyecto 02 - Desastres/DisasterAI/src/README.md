# Código del proyecto (`src/`)

Todos los scripts siguen el mismo orden, con encabezados numerados para encontrar cada parte:

1. **Configuración**: todos los valores que se pueden ajustar, con nombre claro y comentario
   (rutas, clases, tamaño de imagen, épocas, tamaño de lote, tasa de aprendizaje, dropout, umbrales...).
   Justo debajo está `leer_opciones()`, que permite cambiar esos valores desde la terminal sin editar el archivo
   (por ejemplo `--epochs 30 --lr 1e-3`). `--help` muestra todas las opciones.
2. **Datos**: lectura de las imágenes, revisión de fuga de datos y peso de cada imagen.
3. **Lotes y aumentación**, **4. Modelo**, **5. Entrenamiento**, **6. Evaluación**, **7. Guardado**
   (los scripts de preparación y de video tienen sus propias secciones, en el orden en que se ejecutan).

## Módulos compartidos

| Archivo | Qué tiene |
|---|---|
| `comun.py` | Rutas del proyecto, tamaño de la caché (144x256), clases de cada modelo, recorte de la TTA, umbrales de detección en video y funciones de imagen (recorte 16:9, quitar bordes negros, histograma). Sin TensorFlow. |
| `comun_modelo.py` | Aumentación de datos, arquitectura de la CNN, mixup, optimizador (AdamW + coseno con calentamiento) y predicción con TTA. |

Así los tres entrenamientos usan exactamente la misma red y la misma aumentación, y `analizar_video.py` y
`tiempo_real.py` usan los mismos umbrales.

## Scripts, en el orden en que se usan

| Paso | Script | Qué hace |
|---|---|---|
| 1 | `preparar_datos.py` | Frames de dron de DisasterView → `cache/{train,val,test}.npz` (split oficial por video) |
| 1 | `preparar_medic.py` | Fotos de MEDIC → `cache/medic_*.npz` |
| 1 | `preparar_usuario.py` | Dataset propio → `cache/usuario_*.npz` (sin frames del video de prueba) |
| 2 | `train_baseline.py` | Línea base de la primera entrega (27.4%) |
| 2 | `train_mejorado.py` | CNN de 4 clases con dron → `models/cnn_mejorada.keras` |
| 2 | `train_6clases.py` | CNN de 6 clases con dron + MEDIC → `models/cnn_6clases.keras` |
| 2 | `afinar_7clases.py` | Parte del de 6 clases y agrega tsunami con el dataset propio → `models/cnn_7clases.keras` |
| 3 | `evaluar.py` | Métricas de un modelo de 4 clases en val y test |
| 4 | `analizar_video.py` | Analiza un video completo: escenas, CSV, gráfica y video anotado |
| 4 | `tiempo_real.py` | Reproduce un video (o la cámara) mostrando la detección en vivo |

Ejemplo: `.venv311/bin/python src/train_mejorado.py --help`
