# Primera corrida de entrenamiento · DisasterView

**Estado:** corrida piloto completada.  
**Modelo:** CNN diseñada desde cero, clasificación de escenas RGB a 128 × 128.  
**Datos:** DisasterView RAW; clases `earthquake`, `flood`, `tornado` y `wildfire`.  
**Separación:** por carpeta de video/evento para reducir la fuga de fotogramas casi duplicados.  
**Muestra balanceada:** 700 imágenes por clase para entrenamiento, 250 por clase para validación y 250 por clase para prueba.  
**Entrenamiento:** 5 épocas; 110,948 parámetros.

## Resultado de prueba

- Accuracy: **27.4%** (azar esperado para cuatro clases balanceadas: 25%).
- Macro F1: **0.211**.
- Recall: terremoto **0.0%**, inundación **76.4%**, tornado **16.8%**, incendio forestal **16.4%**.
- El modelo confundió muchas imágenes con inundación y no identificó terremotos en la muestra de prueba.

La calidad todavía no es suficiente para usar el modelo. Este resultado es una línea base diagnóstica: hace falta analizar muestras y anotaciones, entrenar más, y revisar si las etiquetas de evento describen realmente el contenido visual de cada fotograma. No se deben presentar estas métricas como rendimiento final.

## Alcance y límites

Esta corrida clasifica **la categoría de la escena completa** a partir del nombre de la carpeta. No aprende las máscaras poligonales de los archivos `.txt`, por lo que todavía no localiza objetos ni delimita áreas afectadas. Tampoco incluye tsunami ni escenas sin desastre, y el conjunto contiene principalmente imágenes aéreas/UAV.

## Archivos generados

- `models/cnn_disasterview_baseline.keras`: pesos del mejor modelo según pérdida de validación.
- `reports/tables/cnn_disasterview_results.json`: métricas, matriz y cantidades por división.
- `reports/tables/cnn_disasterview_confusion_matrix.csv`: matriz de confusión.
- `reports/tables/cnn_disasterview_training.csv`: historial por época.
- `src/train_baseline.py`: script reproducible de entrenamiento.
