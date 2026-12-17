# Entrenamiento mejorado de la CNN de desastres

Fecha: 13 de diciembre de 2026. Modelo: `models/cnn_mejorada.keras` (CNN propia desde cero, sin pesos preentrenados).

## Resultado: antes y después

Todas las cifras son sobre el **conjunto de prueba oficial** de DisasterView (`split_manifest.json`): 4,242 imágenes de 119 videos que el modelo **nunca vio** al entrenar. Ningún video aparece en dos conjuntos.

| Métrica (test) | Línea base (`cnn_disasterview_baseline.keras`) | CNN mejorada |
|---|---|---|
| Exactitud por imagen | **27.6%** | **66.6%** |
| F1 macro por imagen | 0.163 | 0.598 |
| Exactitud por video (promedio de sus frames) | no medida | **81.5%** |

- La línea base predecía "flood" en 3,893 de 4,242 imágenes: en la práctica no había aprendido nada.
- Por imagen, la CNN mejorada sin TTA saca 65.8%, y con TTA (ver abajo) 66.6%.
- Por video, sin TTA saca 76.5%, y con TTA 81.5%. Con solo 119 videos, cada video vale 0.84 puntos, así que esa cifra tiene un margen de error de unos ±7 puntos.

En validación (110 videos distintos) los números son parecidos: 67.2% por imagen y 84.5% por video.

### Exactitud por clase en test (por imagen, con TTA)

| Clase | Precisión | Recall |
|---|---|---|
| earthquake | 0.21 | 0.35 |
| flood | 0.75 | 0.57 |
| tornado | 0.74 | 0.80 |
| wildfire | 0.76 | 0.68 |

Matriz de confusión en `reports/tables/confusion_test_cnn_mejorada.csv`. El mayor problema es **earthquake**: se confunde con tornado y wildfire, porque las tres muestran escombros, casas dañadas o humo desde un dron.

## Qué se cambió y por qué

1. **Split oficial por video** (`src/preparar_datos.py`). El script anterior armaba su propio split; ahora se usa `split_manifest.json` del dataset, que el propio datasheet recomienda para evitar fuga de datos. El script valida que ningún video esté en dos conjuntos.
2. **Todos los datos.** Antes se usaban 700 imágenes por clase (2,800). Ahora se usan las 21,392 de entrenamiento, reducidas una sola vez a 144×256 (16:9) y guardadas en `cache/*.npz` para que cada época sea rápida.
3. **Peso por muestra.** Tornado tiene 4 veces más imágenes que earthquake, y algunos videos tienen cientos de frames. Cada imagen pesa `1/sqrt(frames de su video)`, y luego se balancean las clases. Así el modelo no se aprende de memoria los videos largos.
4. **Aumentación de datos**: recorte aleatorio, espejo horizontal, rotación leve, brillo y contraste.
5. **Mixup** (α=0.2): mezcla pares de imágenes y sus etiquetas. Fue lo que más frenó el sobreajuste. En el primer intento sin mixup, la exactitud de validación llegó a 60% en la época 6 y luego bajó a 44% mientras la de entrenamiento seguía subiendo.
6. **Arquitectura propia más profunda**: 4 bloques de dos convoluciones con conexión de atajo, BatchNorm, activación swish, Global Average Pooling y Dropout 0.4. Son 1.8 millones de parámetros, entrada de 96×176.
7. **Entrenamiento**: AdamW, tasa de aprendizaje con calentamiento y decaimiento coseno, label smoothing 0.1, 24 épocas. Se guarda la época con mejor exactitud de **validación**.
8. **TTA (test-time augmentation)**: se promedia la predicción de la imagen original, la espejada y un recorte central. Se decidió usarlo porque mejoró **validación** (66.1% a 67.2%), antes de mirar test.
9. **Votación por video**: se promedian las probabilidades de todos los frames de un video. Así lo usaría el notebook de video (`05_video.ipynb`).

## Por qué no llega a 80–90% por imagen

- **Las etiquetas son del video, no de la imagen.** Cada video se etiquetó según la búsqueda de YouTube con la que se descargó ("drone tornado damage", "drone earthquake damage"…). Muchos frames de un video de terremoto o de tornado son casi iguales: casas destruidas vistas desde arriba. Un frame de bosque sin humo dentro de un video de incendio tampoco tiene nada que lo distinga. Ninguna red puede acertar esos frames con seguridad.
- **Pocos videos distintos.** Hay 21 mil imágenes, pero solo 545 videos de entrenamiento, y earthquake tiene apenas 75 videos en total. El modelo necesita variedad de escenas, no más frames del mismo video.
- **Sin preentrenamiento.** Las reglas del proyecto prohíben pesos preentrenados. Con una red preentrenada en ImageNet, esta tarea suele subir 10–15 puntos, pero eso no está permitido aquí.
- La propia documentación del dataset dice que las anotaciones son automáticas (CLIP) y que el 8.7% de los frames tiene baja confianza.

Por eso, la cifra honesta que se acerca a la meta es la **exactitud por video, 81.5%**. Lograr 80–90% por imagen evaluando sobre imágenes de entrenamiento o de los mismos videos sería fuga de datos.

## Qué datos harían falta para subir más

1. **Más videos de terremoto** (hoy son 75). Es la clase más débil y la que más baja el promedio.
2. **Etiquetado por imagen o filtrado**: quitar los frames que no muestran el desastre, o usar `quality_report.csv` del dataset (no viene en esta copia) para descartar los de baja confianza.
3. **Más videos distintos de cada clase**, aunque traigan pocos frames cada uno.
4. Si el profesor lo permite, **una red preentrenada** como punto de comparación.

## Experimento: agregar imágenes externas (AIDER)

Se buscaron datasets públicos de desastres vistos desde dron. El más compatible fue **AIDER** ([Zenodo](https://zenodo.org/records/3888300), CC BY 4.0, Kyrkou y Theocharides 2020). Aporta 511 fotos aéreas de edificios colapsados (se usaron como earthquake), 526 de inundación y 521 de incendio. No trae tornados. Las imágenes se sumaron **solo a entrenamiento**. Validación y prueba siguen siendo los mismos videos de DisasterView, así que la comparación es justa.

| Test (con TTA) | Solo DisasterView | DisasterView + AIDER |
|---|---|---|
| Exactitud por imagen | **66.6%** | 65.1% |
| F1 macro | **0.598** | 0.576 |
| Exactitud por video | **81.5%** | 74.8% |
| Recall de earthquake | **0.35** | 0.29 |

En validación, AIDER subió apenas la exactitud por imagen (67.2% a 67.6%) y bajó la de video (84.5% a 79.1%).

**Conclusión: AIDER no mejora el modelo, así que se mantiene `cnn_mejorada.keras` (solo DisasterView).** El motivo es el cambio de dominio. Las fotos de AIDER vienen de internet, son pequeñas (muchas de unos 250×250), de estilos variados y algunas tienen texto encima. Los frames de DisasterView son de video de dron en 1080p. Lo que el modelo aprende de AIDER no se traslada a los videos de prueba. Agregar imágenes solo sirve si se parecen a las que se van a clasificar.

Como el experimento se descartó, el 17 dic 2026 se quitaron del proyecto su script (`preparar_aider.py`), la opción `--extra` de `train_mejorado.py` y sus tablas. Los números de arriba son los que se obtuvieron.

Otras fuentes que se revisaron:
- UAVs-TEBDE (terremoto de Turquía 2023, Mendeley): 1,636 imágenes de fuentes mezcladas, con el mismo problema de dominio.
- EarthquakeNet (Hugging Face): requiere solicitar acceso.
- xBD: imágenes de satélite, no de dron.

Lo que sí ayudaría son **más videos de dron de terremotos**, de los que se extraigan frames con el mismo proceso de DisasterView.

## Cómo reproducirlo (Mac, `.venv311`)

```bash
cd "Inteligencia Artificial/Proyecto 02 - DisasterAI/DisasterAI"
.venv311/bin/python src/preparar_datos.py      # una vez: crea cache/{train,val,test}.npz (~2 min)
.venv311/bin/python src/train_mejorado.py      # entrena 24 épocas y guarda models/cnn_mejorada.keras
.venv311/bin/python src/evaluar.py             # métricas en val y test, con y sin TTA
```

Se entrenó en CPU (4 núcleos) en unos 70 minutos. En una Mac con `tensorflow-metal` debería tardar menos. Como el entrenamiento tiene aleatoriedad, una nueva corrida puede dar 1 o 2 puntos de diferencia.

Archivos: `reports/tables/resultados_cnn_mejorada.json` (todas las métricas) y `reports/tables/entrenamiento_mejorada.csv` (curva por época).
