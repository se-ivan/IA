# Modelo base y flujo de imagen a imagen

## Elección

**FLUX.2 Klein Base 4B** (`black-forest-labs/FLUX.2-klein-base-4B`) con **MFLUX**, la implementación de MLX para Apple Silicon.

La familia FLUX.2 Klein 4B permite image-edit y LoRA en MFLUX. La variante Base está disponible para entrenar una LoRA y su licencia publicada es Apache 2.0. Para mantener compatibilidad directa, la propuesta usa la variante Base tanto en el ajuste como en el comando de edición.

## Flujo previsto

1. Entrenar una LoRA de estilo con imágenes de referencia del aspecto final y captions.
2. Dar una foto al comando `mflux-generate-flux2-edit` junto con una instrucción de edición y la LoRA.
3. Comparar el resultado con la foto original y ajustar el prompt, la fuerza de LoRA y los parámetros.

Así el uso final sí es de imagen a imagen. El entrenamiento propuesto aprende el aspecto de salida de las referencias; no aprende una correspondencia exacta entre cada foto original y su versión filtrada. La edición generativa puede variar pequeños rasgos, composición o fondo.

## Límite del Mac de 24 GB

La documentación oficial de MFLUX señala que el fine-tuning de edición con pares de entrada/salida para FLUX.2 Klein Base requiere 32–36 GB, aun con checkpointing de gradiente, Q8 y `low_ram`. Por eso no configuro entrenamiento con pares como la ruta local.

Para el ajuste de estilo texto-imagen en 24 GB, la receta Q8/512 px/lote 1/checkpointing es un intento de bajo consumo, no una garantía oficial de memoria. El primer paso será una corrida corta; si macOS termina el proceso por presión de memoria, el entrenamiento deberá hacerse en un equipo con más memoria y la inferencia puede seguir en el Mac.

La variante Base sirve para el entrenamiento, pero MFLUX advierte que normalmente edita con más lentitud y menor calidad general que la variante Klein destilada. No cambiaré de variante de inferencia sin validar que el adaptador entrenado en Base funcione bien en ella.

## Por qué los filtros no cuestan lo mismo

- **Mosaico:** el más fácil como filtro funcional y exacto. Puede implementarse con OpenCV/Pillow sin fine-tuning ni dataset; si se desea un filtro de mosaico geométrico repetible, esa es la mejor ruta.
- **Pop Art:** sencillo de aprender mediante LoRA, porque suele tener colores planos, contornos marcados y paletas repetibles (fue la primera versión del proyecto).
- **Chibi:** también adecuado para LoRA: contornos limpios, colores planos y proporciones muy reconocibles (cabeza grande, cuerpo pequeño, ojos grandes).
- **Ghibli:** el más difícil de aprender de manera consistente; el estilo cubre escenas, iluminación, personajes y fondos variados.

El filtro elegido es chibi. El dataset usa el token activador `chibi_style`; los ejemplos de internet se conservan con su procedencia registrada. No se incorporan salidas generadas por Magnific porque sus términos prohíben entrenar otros modelos con ellas. La licencia estándar de su stock también prohíbe usos de IA/ML; solo una licencia especial explícita podría habilitarlo.

## Referencias

- [Black Forest Labs: modelo y variantes FLUX.2](https://github.com/black-forest-labs/flux2)
- [Tarjeta FLUX.2 Klein Base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B)
- [MFLUX: FLUX.2, image-edit, LoRA y entrenamiento](https://github.com/mflux-community/mflux/blob/main/src/mflux/models/flux2/README.md)
- [MFLUX: formato de datos, modos de entrenamiento y memoria](https://github.com/mflux-community/mflux/blob/main/src/mflux/models/common/README.md)
