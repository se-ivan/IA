# Modelo de 6 clases con fotos a nivel de calle (MEDIC)

Fecha: 16 de diciembre de 2026. Modelo: `models/cnn_6clases.keras` (+ `cnn_6clases.json` con los nombres de las clases). Es una CNN propia desde cero, sin pesos preentrenados, con la misma arquitectura que `cnn_mejorada.keras`.

## Por qué se hizo

El modelo anterior solo conocía tomas de dron (DisasterView), y en el video `sin nombre.mp4`, grabado a nivel de calle, se perdía. Para enseñarle ese punto de vista se agregó **MEDIC** (Alam et al., 2023): 71 mil fotos de desastres publicadas en redes sociales, con licencia CC BY-NC-SA 4.0 (solo uso no comercial, hay que citar el artículo). Se descargó de la copia oficial en el repositorio de la Biblioteca Nacional de Qatar ([doi:10.57945/manara.27852075](https://doi.org/10.57945/manara.27852075)), porque el sitio original no respondía.

## Clases

| # | Clase | Viene de |
|---|---|---|
| 0 | terremoto | DisasterView earthquake + MEDIC earthquake |
| 1 | inundación | DisasterView flood + MEDIC flood |
| 2 | tornado/huracán | DisasterView tornado + MEDIC hurricane |
| 3 | incendio | DisasterView wildfire + MEDIC fire |
| 4 | deslave | MEDIC landslide |
| 5 | sin desastre | MEDIC not_disaster |

- MEDIC no tiene tornado, pero sí huracán, así que se juntaron en una clase de viento o tormenta.
- Ninguno de los dos datasets trae tsunami.
- `other_disaster` de MEDIC se descartó, porque es una mezcla de casos que no encajan en ninguna clase.

## Datos y reglas

- **DisasterView**: las mismas 21,392 imágenes de entrenamiento y el mismo split por video de antes.
- **MEDIC**: se usó su split oficial (train, dev y test), y se comprobó que ninguna foto se repite entre conjuntos.
  - Train: máximo 5,000 fotos por clase (20,779 en total). Terremoto y "sin desastre" tienen muchas más, y se recortaron para que no dominen ni llenen la memoria.
  - Val: 4,172 fotos. Test: 7,149 fotos. En los dos se tomaron como máximo 1,500 de "sin desastre".
- Dentro de cada clase, la mitad del peso va a las fotos de calle y la otra mitad a las de dron. Se mantienen el peso por video, el mixup, la aumentación y el TTA.
- La época se eligió con validación (dron y calle juntas). Test se evaluó **una sola vez** al final.
- El entorno se reinició en la época 19 de 24. Las últimas 5 épocas se hicieron desde el mejor punto guardado, con la tasa de aprendizaje baja del final del coseno (`--continuar`). No superaron la validación de la época 15 (61.2%), así que el modelo final es el de esa época.

## Resultados en prueba

| Conjunto de prueba | Modelo de 4 clases (`cnn_mejorada`) | Modelo de 6 clases (`cnn_6clases`) |
|---|---|---|
| Fotos de calle MEDIC, solo las 4 clases comunes (5,318 fotos) | 47.7% | **66.9%** |
| Fotos de calle MEDIC, las 6 clases (7,149 fotos; al azar sería 16.7%) | no aplica | **59.3%** (F1 macro 0.58) |
| Dron DisasterView, por imagen, eligiendo entre sus 4 clases | 66.6% | **68.0%** |
| Dron DisasterView, por imagen, eligiendo entre las 6 clases | no aplica | 64.2% |
| Dron DisasterView, por video | **81.5%** | 76.5% |

En las fotos de calle, el modelo de 6 clases acierta por clase:

| Clase | Precisión | Recall |
|---|---|---|
| terremoto | 0.77 | 0.52 |
| inundación | 0.79 | 0.55 |
| tornado/huracán | 0.51 | 0.53 |
| incendio | 0.56 | 0.68 |
| deslave | 0.37 | 0.69 |
| sin desastre | 0.55 | 0.72 |

**MEDIC sí sirvió para fotos a nivel de calle**: en las mismas 4 clases pasó de 47.7% a 66.9%, y no empeoró en dron por imagen.

## Pero en el video `sin nombre.mp4` empeoró

Se analizó el video con el mismo `analizar_video.py` (escenas + vibración):

| Tramo | 4 clases + vibración | 6 clases + vibración |
|---|---|---|
| Incendio | 14% | 0% (dice "sin desastre") |
| Tsunami (cuenta como inundación) | 33% | 33% |
| Tornado | **100%** | 0% (dice "sin desastre") |
| Deslave | no es clase | 0% (dice tornado/huracán y terremoto) |
| Terremoto | 71% | 71% (los dos por vibración) |
| **Total sin deslave** | **60%** | **33%** |

Una explicación probable: **las fotos de MEDIC son del después**, como escombros, calles inundadas, árboles caídos o casas quemadas. **El video muestra el desastre mientras pasa**: el fuego ardiendo de noche, el embudo del tornado visto desde un auto, la ola llegando. Un embudo a lo lejos en un campo verde se parece más a "sin desastre" (campo y cielo) que a las fotos de huracán de MEDIC. Además, se evaluó con un solo video, así que estas cifras tienen mucho margen de error.

Por eso `analizar_video.py` sigue usando por defecto el modelo de 4 clases. El de 6 clases se usa con `--modelo models/cnn_6clases.keras` y sirve mejor para **fotos** a nivel de calle.

## Qué haría falta para videos como este

Frames de **videos de desastres mientras suceden, grabados desde el suelo** (cámaras fijas, celulares, dashcams), etiquetados por video y con split por video, igual que DisasterView. Ningún dataset público que encontré tiene eso para estas clases. Habría que armarlo: juntar unos 30–50 videos por clase, extraer 1 frame por segundo y separar los videos entre entrenamiento y prueba. `sin nombre.mp4` debe quedar fuera del entrenamiento para poder seguir usándolo como prueba.

## Cómo reproducirlo

```bash
# 1. Descarga MEDIC.tar.gz (10.9 GB) de https://doi.org/10.57945/manara.27852075
#    y descomprímelo en  Proyecto 2/Dataset/MEDIC/
cd "Inteligencia Artificial/Proyecto 02 - DisasterAI/DisasterAI"
.venv311/bin/python src/preparar_datos.py       # DisasterView -> cache/{train,val,test}.npz (si no lo hiciste antes)
.venv311/bin/python src/preparar_medic.py       # MEDIC -> cache/medic_{train,val,test}.npz (~1 min)
.venv311/bin/python src/train_6clases.py        # 24 épocas, ~3 h en CPU de 4 núcleos
.venv311/bin/python src/analizar_video.py "video.mp4" --modelo models/cnn_6clases.keras
```

Resultados completos: `reports/tables/resultados_6clases.json` y `reports/tables/entrenamiento_6clases.csv`. El análisis del video con este modelo está en `reports/video_sin_nombre_6clases/`.
