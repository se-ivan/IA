# Datos del proyecto

No agregues imágenes sin revisar su origen, permiso y condiciones de uso. Conserva los originales en `raw/` y prepara copias seleccionadas en `train/` y `validation/`.

La receta local propuesta es una LoRA de estilo: `train/` y `validation/` contienen imágenes que muestran el aspecto final que se quiere aprender. No son pares antes/después. Las fotos que se transformarán se pasan como entrada a `scripts/run_i2i.sh`.

El estilo actual es chibi: 22 imágenes en `train/` y 2 en `validation/`, que descarga `scripts/prepare_chibi_dataset.py`; su inventario `sources_chibi.csv` registra el origen, autor, licencia y modificaciones de cada imagen (hay recursos CC0, de dominio público y con licencias que requieren atribución). La primera versión del proyecto usó un dataset Pop Art, que ya no se incluye.

No agregues salidas generadas por Magnific a `train/` o `validation/`: la sección 6.3 de sus [términos de productos de IA](https://www.magnific.com/legal/ai-products) prohíbe usarlas para entrenar otro modelo. La licencia estándar de stock de Magnific también excluye usos de IA/ML; solo incorpora un recurso si una licencia especial lo autoriza explícitamente. Puedes ampliar el conjunto con imágenes propias o recursos compatibles y registrar sus atribuciones.

Para cada imagen de entrenamiento crea un archivo `.txt` con el mismo nombre base:

```text
foto_01.jpg
foto_01.txt
```

Usa formatos `.jpg`, `.jpeg`, `.png` o `.webp`. Cada caption debe ocupar una sola línea, describir el contenido visible y ser UTF-8. El token activador es `chibi_style`; los captions ya lo incluyen.

No mezcles ejemplos reservados para validación en `train/`. Mantén el inventario de procedencia, licencia, autor y modificaciones en `sources_chibi.csv` cuando incorpores imágenes.

Si más adelante se decide hacer fine-tuning de edición con pares, MFLUX espera una estructura diferente: `nombre_in.png`, `nombre_out.png` y `nombre_in.txt`. Esa ruta está documentada, pero el entrenamiento de edición en FLUX.2 Klein Base se reporta para equipos de 32–36 GB; no es la receta prevista para este Mac de 24 GB.
