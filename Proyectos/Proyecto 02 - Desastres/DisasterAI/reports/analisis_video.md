# Detección de desastres en un video nuevo

Fecha: 15 de diciembre de 2026. Video: `sin nombre.mp4` (152 s, 1080p, 30 fps).
Script: `src/analizar_video.py`. Resultados: `reports/video_sin_nombre/`.

## Qué tiene el video

Lo revisé frame por frame para saber qué pasa en cada tramo. Esto es la "respuesta correcta" contra la que se mide el modelo. El video **no** se usó para entrenar.

| Tramo | Qué se ve | ¿Es clase del modelo? |
|---|---|---|
| 0–17 s | Incendio de edificio y autos, de noche, a nivel de calle | sí: incendio |
| 17–50 s | Tsunami de 2004 en Sri Lanka, grabado desde un hotel | no (lo más cercano es inundación) |
| 50–80 s | Tornado grabado desde un auto, con cámaras del conductor | sí: tornado |
| 80–110 s | Deslave/flujo de lodo en Atami, Japón (2021) | no |
| 110–152 s | Sismo en Kumamoto: cámara fija sobre la ciudad que tiembla, luego una redacción y un aeropuerto | sí: terremoto |

## Cómo se procesa el video

1. **Dividir en frames.** OpenCV lee el video a 10 frames por segundo para medir movimiento y detectar cortes, y a 2 por segundo para la CNN (305 frames).
2. **Detectar cortes de escena.** Se compara el histograma de color y se buscan picos de diferencia entre frames seguidos. Encontró 13 escenas, que coinciden con los cortes reales.
3. **Quitar bordes negros** de los videos verticales antes de clasificar.
4. **Clasificar cada frame** con `cnn_mejorada.keras`, con TTA.
5. **Votar por escena.** Se promedian las probabilidades de todos los frames de una escena.
6. **Detector de vibración para sismos.** La CNN no puede reconocer un sismo en una ciudad que todavía no se ha caído: la imagen se ve normal. Lo que lo delata es que **toda la cámara se sacude**. Con correlación de fase se mide cuánto se desplaza la imagen entre frames. Se mira la *sacudida*, es decir, qué tan rápido cambia ese desplazamiento. Un paneo o un auto que avanza se mueven parejo, pero un sismo cambia de dirección muchas veces por segundo. Si en una ventana de 2 segundos la mayoría (60%) de las mediciones tienen una sacudida de 10 px o más (en una imagen de 320 de ancho), la escena se marca como terremoto.

   *Cambio (16 dic):* antes se pedía que la sacudida mediana pasara de 10 px durante 3 segundos seguidos. En el sismo real la imagen se barre o se congela por momentos, la correlación de fase se pierde y la racha se reiniciaba: en tiempo real el sismo de Kumamoto (empieza a temblar a los 115 s) se marcaba hasta los ~125 s. Con la ventana de 2 s se marca a los 116.7 s. En el resto del video la ventana nunca pasa de 45% (el tsunami grabado a mano es lo que más se acerca), así que no hay falsos positivos. Ojo: esto se ajustó con este único video de sismo.
7. **Marcar "poco seguro"** cuando la probabilidad promedio de la escena es menor a 0.45.

## Resultados

| Tramo | Acierto por frame (CNN sola) | Acierto con escenas + vibración |
|---|---|---|
| Incendio | 51% | 14% |
| Tsunami (cuenta como acierto si dice inundación) | 36% | 33% |
| Tornado | 73% | **100%** |
| Terremoto | 0% | **71%** |
| **Total** (sin el deslave) | **35%** | **60%** |

El deslave no está en las clases, así que no se puede acertar. El sistema lo marcó como inundación y luego como terremoto, las dos veces como poco seguro.

- **Terremoto, de 0% a 71%.** Es la mejora principal, y viene del detector de vibración, no de la CNN. En los 30 s de la cámara de la ciudad, la CNN decía "incendio" (0.75), probablemente por la bruma y los tonos beige. La vibración llegó a 15–28 px, contra un máximo de 8 en el resto del video. El 29% que falta son la redacción y el aeropuerto: ahí la cámara no se sacude y la escena no muestra daño.
- **Tornado, 100%.** La votación por escena corrige los frames sueltos que fallaban.
- **Incendio empeoró por escena.** La escena principal (0–15 s) quedó en "terremoto" con 0.40, apenas arriba de incendio (0.39). Es un empate que se rompió hacia el lado equivocado, y el sistema lo marcó como poco seguro.
- **Un error con confianza alta:** los primeros 2 s del tsunami (vista desde un balcón con escombros) salieron "terremoto" con 0.82.
- **Casi todo sale "poco seguro".** Fuera de la parte del sismo, la CNN rara vez pasa de 0.45 en este video.

Archivos generados:
- `escenas.csv`: una fila por escena
- `frames.csv`: probabilidades por frame
- `linea_tiempo.png`: gráfica de probabilidades y vibración
- `video_anotado.mp4`: el video con la etiqueta encima

## Por qué el modelo no reconoce bien este video

El modelo se entrenó **solo con tomas aéreas de dron** (DisasterView). Este video es **a nivel de calle o desde un edificio**: autos, palmeras, una redacción. La CNN nunca vio desastres desde ese ángulo, así que sus probabilidades quedan entre 0.3 y 0.45, casi al azar. Es el mismo problema que con AIDER: el modelo solo funciona bien con imágenes parecidas a las de entrenamiento.

Además, el video trae dos desastres que el modelo no conoce: **tsunami** y **deslave**. Tu README contemplaba seis clases (incendios, inundaciones, sin_desastre, terremotos, tornados, tsunamis), pero el dataset solo trae cuatro.

## Qué haría falta para que funcione en videos así

1. **Imágenes de desastres a nivel de calle.** El candidato más fuerte es **MEDIC** ([crisisnlp.qcri.org/medic](https://crisisnlp.qcri.org/medic/)): 71 mil fotos de redes sociales, con las clases terremoto, incendio, inundación, huracán, deslave, otro desastre y sin desastre. Pesa unos 11 GB y su licencia es CC BY-NC-SA 4.0 (uso no comercial, sirve para un proyecto de clase). No trae tornado ni tsunami como clases propias.
2. **Clases para tsunami y "sin desastre".** Con "sin desastre", el sistema podría decir "aquí no pasa nada", por ejemplo en la redacción.
3. **Probar el detector de vibración con más videos de sismos.** El umbral de 10 px se calibró con este único video. Hay que comprobarlo con otros sismos y con videos grabados a mano caminando, que también se mueven.
4. **Un modelo temporal** (la LSTM de `06_lstm.ipynb`) que use la secuencia de frames. Un tsunami o un deslave se reconocen mejor por cómo se mueve el agua o el lodo que por una sola imagen.

## Cómo usarlo

```bash
cd "Inteligencia Artificial/Proyecto 02 - DisasterAI/DisasterAI"
.venv311/bin/python src/analizar_video.py "/ruta/a/tu video.mp4"
# opciones: --salida carpeta  --umbral-confianza 0.45  --umbral-vibracion 10  --sin-video
```

Necesita `opencv-python` y `matplotlib` (ya están en `requirements.txt`). Si hay `ffmpeg` instalado, el video anotado se guarda en H.264, más ligero. Si no, se guarda tal como lo escribe OpenCV. En CPU tarda unos 90 s con un video de 2.5 minutos.
