# Modelo de 7 clases con el dataset propio (tsunami incluido)

Fecha: 16 de diciembre de 2026.

## Resumen

Con el dataset adicional (`dataset.zip`, 5,895 imágenes a nivel de calle) se afinó el modelo de 6 clases y se le agregó
la clase **tsunami**. El resultado es `models/cnn_7clases.keras`.

| Prueba | Antes (mejor modelo anterior) | Ahora (`cnn_7clases`) |
|---|---|---|
| Test de tu dataset (851 imágenes, 5 clases) | 43.4% (`cnn_6clases`, no conoce tsunami) | **76.4%** |
| Test de tu dataset, solo las 4 clases comunes (699) | 58.5% (`cnn_6clases`) | **78.3%** |
| Tu video `sin nombre.mp4`, por escena (sin deslave) | 60% (`cnn_mejorada` + vibración) | **71%** |
| Tu video, por frame (sin deslave) | 35% | **44%** |
| MEDIC test (fotos a nivel de calle, 6 clases) | 59.3% (`cnn_6clases`) | 58.2% |
| DisasterView test (dron), por imagen, 4 clases | 66.6% (`cnn_mejorada`) | 65.7% |
| DisasterView test (dron), por video | 81.5% (`cnn_mejorada`) | 79.0% |

Mejora mucho en imágenes parecidas a las tuyas y en el video. En las fotos de dron baja un punto, porque el modelo
reparte su capacidad entre dron, calle y tsunami. La regla del curso se respeta: la red es nuestra, entrenada desde
cero. Aquí solo se siguió entrenando a partir de nuestros propios pesos (`cnn_6clases.keras`), sin pesos de terceros.

## 1. Qué trae el dataset

| Clase del zip | Imágenes | Clase del modelo |
|---|---|---|
| incendio | 1,009 | incendio |
| inundacion | 1,523 | inundación |
| terremoto | 1,255 | terremoto |
| tornado | 1,038 | tornado/huracán |
| tsunami | 1,075 | tsunami (nueva) |

Todas son de 320×240. Muchas vienen en series del mismo video (`tornado7_*`, `tohoku_116832_*`, `sismo_q3_*`, etc.).

### Hallazgo importante: 290 imágenes son frames del video de prueba

Las 290 imágenes `revision_*` son frames de `sin nombre.mp4`. Lo comprobé de dos formas:

- Sus números de frame caen justo en los tramos del video.
- 248 de ellas coinciden con un frame del video con similitud de 0.9 o más.

Si se entrenaba con ellas, el resultado en el video quedaba inflado, porque el modelo ya habría visto las respuestas.
Por eso **no se usan para entrenar** y se guardan aparte en `cache/usuario_video.npz`. Además, en esas imágenes el
tramo del deslave (Atami, 80 a 110 s) está etiquetado como `inundacion`.

También se quitaron 20 imágenes que eran casi copias de imágenes de prueba de DisasterView o de MEDIC.

## 2. Separación sin fuga de datos

Con `src/preparar_usuario.py`:

1. Las imágenes de una misma serie o video forman un grupo (por el prefijo del nombre).
2. Las casi copias (similitud ≥ 0.95 entre miniaturas de 32×24) se unen al mismo grupo.
3. Cada grupo cae completo en train, val o test: 70 / 15 / 15 por clase, semilla 42.

Resultado: **train 3,870, val 864, test 851**. Así el test mide imágenes de videos que el modelo nunca vio.

## 3. Entrenamiento (`src/afinar_7clases.py`)

- Se parte de `cnn_6clases.keras`. La última capa pasa de 6 a 7 salidas: las 6 columnas viejas se copian y la de
  tsunami arranca a partir de la de inundación.
- Cada época toma 14,000 imágenes con muestreo balanceado por origen (dron, calle MEDIC, tu dataset) y por clase.
  Así no se olvida lo aprendido de dron y de MEDIC.
- Usa mixup 0.2, label smoothing 0.1, AdamW, lr 5e-4 con coseno y una época de calentamiento.
- Se guarda la época con mejor promedio de validación de los tres orígenes. Fue la **época 5 de 10**:
  dron 61.8%, MEDIC 54.7%, tu dataset 70.9%.
- Tardó unos 23 minutos en CPU.

## 4. Resultados detallados

### Test de tu dataset (851 imágenes)

Acierto **76.4%**, F1 macro 0.79.

| Clase | Recall |
|---|---|
| terremoto | 67% |
| inundación | 78% |
| tornado/huracán | 86% |
| incendio | 85% |
| tsunami | 68% |

Los errores más comunes son terremoto confundido con tornado o con "sin desastre", y tsunami confundido con
inundación. La segunda confusión es razonable, porque las dos clases tienen agua.

### Tu video (`sin nombre.mp4`)

Se analizó con `src/analizar_video.py`, que ahora usa este modelo por defecto. Para calificar, en el tramo de tsunami
se acepta "tsunami" o "inundación". El deslave no se cuenta, porque ningún dataset tiene deslaves vistos así.

| Tramo | Por frame | Por escena | Antes, por escena (`cnn_mejorada`) |
|---|---|---|---|
| incendio (0–17 s) | 83% | 86% | 14% |
| tsunami (17–50 s) | 15% | 9% | 33% |
| tornado (50–80 s) | 100% | 100% | 100% |
| terremoto (110–152 s) | 11% | 93% | 71% |
| **Total** | **44%** | **71%** | 60% |

El terremoto se acierta casi solo gracias al **detector de vibración de cámara**: la CNN sola no lo reconoce. La
escena del noticiero (140 a 149 s) la marcó como terremoto con baja confianza, así que ese acierto es más suerte que
otra cosa.

Archivos: `reports/video_sin_nombre_7clases/` (escenas.csv, frames.csv, linea_tiempo.png, video_anotado.mp4).

## 5. Limitaciones

- **El tsunami del video sigue fallando.** La mayoría de sus frames salen como tornado/huracán: agua oscura con
  escombros se parece a una tormenta. Las imágenes de tsunami de tu dataset son de pocos videos y no se parecen
  lo suficiente a ese tramo.
- **El deslave del video** sale como tornado o terremoto.
- **El 80–90%** se alcanza en el video de dron por video (79–81%) y casi en tu dataset por imagen (76%), pero no en
  imágenes sueltas de dron ni en el video nuevo. Para eso harían falta más videos distintos por clase, no más frames
  del mismo video.
- El umbral de vibración (10 px) se calibró solo con este video.

## 6. Qué más se puede hacer rápido

1. **Más videos de tsunami, distintos al de prueba.** Es lo que más ayudaría. Basta con 10 a 20 videos cortos, a
   2 frames por segundo. Importa la variedad de videos más que la cantidad de frames.
2. **Si quieres que detecte deslaves,** agrega una carpeta `deslave/` con frames de otros videos de deslaves
   (no del de prueba). `preparar_usuario.py` solo necesita la línea `"deslave": 4` en `MAPA`.
3. **No metas los frames `revision_*` al entrenamiento** si quieres seguir usando ese video como prueba honesta.
   Si en algún momento quieres un modelo "de demostración" que sí los use, hazlo aparte y aclara que ya no sirve
   para medir.
4. **Terremoto:** agrega frames de cámaras fijas y de noticieros durante sismos. Ahí la CNN es débil y depende del
   detector de vibración.

## 7. Cómo reproducirlo

Pon el contenido del zip en `Proyecto 02 - DisasterAI/Dataset/dataset/`, con una carpeta por clase. Luego, desde
`DisasterAI/`:

```bash
# 1. Cache de tu dataset (requiere que ya existan cache/val.npz, test.npz, medic_*.npz de los pasos anteriores)
.venv311/bin/python src/preparar_usuario.py

# 2. Afinar el modelo de 6 clases a 7 clases (unos 20-25 min en CPU)
.venv311/bin/python src/afinar_7clases.py

# 3. Analizar un video (usa cnn_7clases.keras por defecto)
.venv311/bin/python src/analizar_video.py "ruta/al/video.mp4"
```

Tablas: `reports/tables/resultados_7clases.json` (matrices de confusión y recall por prueba) y
`reports/tables/entrenamiento_7clases.json` (validación por época).
