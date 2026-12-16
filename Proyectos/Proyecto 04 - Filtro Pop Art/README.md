# Proyecto 4 — Filtro de imagen a imagen

Infraestructura para ajustar una LoRA Pop Art y usarla al transformar una imagen de entrada con FLUX.2 Klein.

## Diseño elegido

- **Modelo:** FLUX.2 Klein Base 4B (`black-forest-labs/FLUX.2-klein-base-4B`).
- **Runtime y ajuste:** MFLUX sobre MLX/Metal, optimizado para Apple Silicon.
- **Ajuste previsto:** LoRA de estilo a partir de imágenes de referencia del resultado deseado, con captions. Después se usa esa LoRA junto con la imagen original en el modo image-edit de FLUX.2.
- **Perfil inicial:** Q8, 512 px, lote 1 y checkpointing de gradiente. Son parámetros prudentes para intentar el ajuste local con 24 GB; no garantizan que el entrenamiento quepa en toda circunstancia.

Este método produce una transformación generativa: puede cambiar detalles de la entrada. Si se requieren mosaicos geométricos exactos y reproducibles, conviene implementar el mosaico como filtro clásico de imagen, que no necesita fine-tuning. Para un estilo aprendido por LoRA, elegimos Pop Art por ser el más sencillo de definir con ejemplos consistentes.

## Límite de memoria y alcance

MFLUX documenta que el ajuste de edición entrenado con pares antes/después en FLUX.2 Klein Base requiere 32–36 GB incluso con checkpointing, Q8 y `low_ram`. Por eso, esta estructura prepara el camino local de menor riesgo: entrenar una LoRA de estilo con imágenes objetivo y aplicar esa LoRA al editar una foto en el Mac. MFLUX no garantiza que este ajuste de estilo quepa en 24 GB; primero se hará una corrida corta y de baja resolución. Si no cabe, el mismo dataset/configuración se puede llevar a una máquina con más memoria.

La ruta de pares de edición sería `*_in.png` + `*_out.png` + `*_in.txt`, pero no se selecciona como receta local para este equipo. La diferencia se explica en [docs/MODELO_BASE.md](docs/MODELO_BASE.md).

## Estructura

```text
Proyecto 4/
├── configs/             # Receta inicial MFLUX
├── data/
│   ├── raw/             # Originales; no se modifican
│   ├── train/           # Imágenes de referencia del estilo + captions
│   └── validation/      # Referencias que se reservan para comparar
├── docs/                # Decisiones y formato de datos
├── models/              # Adaptadores locales, excluidos de Git
├── outputs/             # Imágenes de entrada/salida
├── runs/                # Checkpoints y registros de entrenamiento
└── scripts/
```

Las imágenes, pesos, checkpoints y salidas están excluidos de Git para no subir material privado ni archivos grandes.

## Preparar el entorno en macOS

Se recomienda Python 3.12; MFLUX 0.24 requiere Python 3.11 o posterior.

```bash
cd "Inteligencia Artificial/Proyecto 04 - Filtro Pop Art con LoRA"
./scripts/setup_macos.sh
```

El instalador crea `.venv` e instala MFLUX. Para señalar otra versión compatible de Python:

```bash
PYTHON_BIN=python3.13 ./scripts/setup_macos.sh
```

## Preparar las imágenes de estilo

Coloca en `data/train/` imágenes autorizadas que representen el resultado visual que se quiere aprender. Cada imagen requiere un caption UTF-8 de una línea con el mismo nombre base. Para Pop Art, el token activador inicial es `popart_style`. Las fotos que quieras transformar se pasan después al script de inferencia; no se mezclan con las imágenes de entrenamiento.

```text
data/train/
├── ejemplo_001.jpg
├── ejemplo_001.txt
├── ejemplo_002.png
└── ejemplo_002.txt
```

Deja ejemplos aparte en `data/validation/`. Registra origen, autor y permisos en [data/sources_popart.csv](data/sources_popart.csv). El estilo elegido es Pop Art y el token activador inicial es `popart_style`.

La carpeta incluye 12 imágenes de entrenamiento y 2 de validación, recopiladas de Wikimedia Commons y Openclipart. Hay ejemplos geométricos y de cómic retro. Varias ilustraciones pertenecen a una misma serie, así que conviene ampliar la variedad antes del ajuste final. Los PNG descargados de las referencias adicionales están en `data/raw/referencias_libres/`. No uses imágenes generadas por Magnific para entrenar esta LoRA: sus términos de IA prohíben usar sus salidas para entrenar otro modelo. La licencia estándar del stock de Magnific también prohíbe el uso en aprendizaje automático; solo se podría usar un recurso con una licencia especial que autorice expresamente el entrenamiento.

Revisa que existan los captions y que las imágenes se puedan leer:

```bash
source .venv/bin/activate
python scripts/validate_dataset.py --root data/train
```

## Entrenar la LoRA

Cuando el dataset esté completo y revisado:

```bash
source .venv/bin/activate
./scripts/run_train.sh
```

La configuración está en [configs/train.json](configs/train.json). Empieza con una corrida corta. Revisa los previews y el uso de memoria antes de aumentar pasos, resolución o cantidad de imágenes. MFLUX guarda el estado del entrenamiento en checkpoints ZIP; inspecciona el checkpoint final y localiza su adaptador `.safetensors` para copiarlo a `models/`.

## Aplicar el estilo a una imagen

El script usa una imagen como referencia de edición y acepta una instrucción para el estilo. Una vez extraída la LoRA, define su ruta en `LORA_PATH`:

```bash
source .venv/bin/activate
LORA_PATH="models/mi_estilo.safetensors" \
  ./scripts/run_i2i.sh "../foto.jpg" \
  "Aplica un filtro Pop Art y conserva la composición, las personas y los objetos principales" \
  "outputs/foto_estilizada.png"
```

Para probar el modo image-edit sin LoRA, deja `LORA_PATH` sin definir. Los parámetros `STEPS`, `GUIDANCE` y `LORA_SCALE` se pueden cambiar mediante variables de entorno.

## Interfaz web local

Abre `Abrir-Pop-Art.command` con doble clic desde Finder. Se iniciará el servidor en Terminal y se abrirá la interfaz en tu navegador. Deja esa ventana de Terminal abierta mientras usas el proyecto.

También puedes iniciar desde Terminal, dentro de la carpeta del proyecto:

```bash
./scripts/run_ui.sh --open
```

La dirección habitual es `http://127.0.0.1:8765`. Si el puerto está ocupado, Terminal muestra el puerto libre asignado. Puedes fijar uno con `--port 8780`.

1. Carga o arrastra una imagen PNG, JPG o WebP de hasta 25 MB.
2. Para aplicar tu LoRA, selecciona un adaptador o pulsa **Usar último entrenamiento** si todavía está guardado como checkpoint.
3. Pulsa **Generar estilo Pop Art**. La interfaz muestra el avance y, al terminar, permite comparar el original con el resultado y descargar el PNG.

La generación usa Metal en el Mac. Si **Diagnóstico** indica que MFLUX no tiene acceso a la GPU, abre el lanzador desde Finder en tu sesión de macOS. La primera generación puede tardar más si aún se necesitan los pesos. La interfaz inicia con 512 px, 20 pasos y cuantización Q8. Puedes cambiarlos en **Ajustes de generación**.

## Licencias y procedencia

La licencia del modelo no concede derechos sobre las imágenes de entrenamiento. Usa imágenes propias, con permiso o bajo licencias compatibles; revisa también la licencia del modelo antes de distribuir una LoRA o resultados.

Magnific prohíbe utilizar sus salidas generadas para entrenar otros modelos en la sección 6.3 de sus [términos de productos de IA](https://www.magnific.com/legal/ai-products). La licencia estándar de su contenido de stock también prohíbe usarlo para fines de IA o aprendizaje automático; una licencia especial solo prevalece si autoriza ese uso de forma explícita ([términos de uso, 8.1](https://www.magnific.com/legal/terms-of-use/)).

## Referencias técnicas

- [Tarjeta del modelo FLUX.2 Klein Base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B)
- [Guía FLUX.2 de MFLUX: image-edit, fine-tuning y uso de LoRA](https://github.com/mflux-community/mflux/blob/main/src/mflux/models/flux2/README.md)
- [MFLUX: datasets, entrenamiento, checkpoints y memoria](https://github.com/mflux-community/mflux/blob/main/src/mflux/models/common/README.md)
- [MFLUX 0.24.0](https://pypi.org/project/mflux/0.24.0/)
