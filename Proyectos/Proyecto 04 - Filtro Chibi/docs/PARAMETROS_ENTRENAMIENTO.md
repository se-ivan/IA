# Parámetros de entrenamiento de la LoRA chibi

El entrenamiento se configura en `configs/train.json` y se lanza con `./scripts/run_train.sh`
(que ejecuta `mflux-train --config configs/train.json`). JSON no admite comentarios, por eso
cada campo se explica aquí.

**Qué es una LoRA:** el modelo FLUX.2 Klein (≈4 000 millones de pesos) **no se modifica**.
Se le agregan matrices pequeñas en algunas capas y **solo esas** se entrenan. El archivo
resultante (`*_adapter.safetensors`, ~48 MB) es el "estilo chibi" que se suma al modelo al generar.

## Resumen numérico

| Dato | Valor |
|---|---|
| Imágenes de entrenamiento | 22 (`data/train/chibi_*.png` + `.txt`) |
| Épocas | 12 |
| Pasos de entrenamiento totales | 22 imágenes × 12 épocas ÷ lote 1 = **264** |
| Checkpoint cada | 4 pasos → 66 checkpoints |
| Tiempo medido en esta Mac | ~1.5 min por paso → ~6.5 h en total |

## 1. Modelo y datos

| Campo | Valor | Qué significa | Si lo subes / bajas |
|---|---|---|---|
| `model` | `flux2-klein-base-4b` | Modelo base sobre el que se entrena la LoRA. La LoRA solo funciona bien con este mismo modelo. | Cambiarlo obliga a reentrenar. |
| `data` | `../data/train` | Carpeta con pares imagen + caption (`chibi_001.png` + `chibi_001.txt`). Ruta relativa a `configs/`. | — |
| `seed` | `42` | Semilla aleatoria: con la misma semilla el entrenamiento es reproducible. | Otro número = resultado ligeramente distinto. |
| `max_resolution` | `512` | Lado máximo (px) al que se reducen las imágenes para entrenar. | Más alto (768, 1024): más detalle pero mucha más memoria y tiempo. Más bajo (384): más rápido, menos detalle. |

## 2. Modelo en memoria

| Campo | Valor | Qué significa | Si lo cambias |
|---|---|---|---|
| `quantize` | `8` | Los pesos del modelo base se guardan en 8 bits en lugar de 16. | `4`: aún menos memoria, algo de pérdida de calidad. Quitarlo: más calidad pero puede no caber en 24 GB. |
| `low_ram` | `true` | MFLUX libera memoria entre etapas. | `false`: un poco más rápido, más riesgo de quedarse sin RAM. |
| `gradient_checkpointing` | `true` | No guarda todos los valores intermedios; los recalcula al retropropagar. Ahorra mucha memoria a cambio de ~30 % más de tiempo. | `false`: más rápido pero mucha más memoria. |

## 3. Ciclo de entrenamiento (`training_loop`)

| Campo | Valor | Qué significa | Si lo subes / bajas |
|---|---|---|---|
| `num_epochs` | `12` | Una **época** = pasar una vez por las 22 imágenes. | Más épocas: el estilo se marca más, pero puede **sobreajustar** (copiar los dibujos del dataset). Menos: estilo débil. |
| `batch_size` | `1` | Imágenes procesadas en cada paso. | Más alto: pasos más estables pero mucha más memoria. |
| `steps` | `40` | Número de pasos del "calendario de ruido" (scheduler) con el que se entrena. | Normalmente no se toca. |
| `timestep_low` / `timestep_high` | `25` / `40` | En cada paso se elige al azar un nivel de ruido entre el paso 25 y el 40 de ese calendario. Así el entrenamiento se concentra en una parte del proceso de difusión en lugar de en todo. | Ampliar el rango (p. ej. 0–40) hace que aprenda también la forma general/composición; estrecharlo lo concentra más en un tipo de detalle. |
| `guidance` | `1.0` | Fuerza del texto usada durante el entrenamiento. | Se deja en 1.0. |

## 4. Optimizador (`optimizer`)

| Campo | Valor | Qué significa | Si lo subes / bajas |
|---|---|---|---|
| `name` | `AdamW` | Algoritmo que ajusta los pesos de la LoRA. Adapta el tamaño del ajuste para cada peso y aplica un pequeño "decaimiento" para que los pesos no crezcan sin control. | — |
| `learning_rate` | `0.0001` (1e-4) | **Tasa de aprendizaje**: qué tanto cambian los pesos en cada paso. | Más alta (3e-4): aprende más rápido pero puede volverse inestable o deformar. Más baja (5e-5): más estable pero necesita más épocas. |

## 5. Capas que entrena la LoRA (`lora_layers`)

Cada entrada dice **en qué capas** se agregan las matrices LoRA y con qué **rango** (`rank`).

| Capas (`module_path`) | Bloques | Qué hacen |
|---|---|---|
| `transformer_blocks.{block}.attn.to_q / to_k / to_v / to_out` | `start 0, end 5` → bloques 0–4 | Atención de la parte de imagen en los bloques "dobles" (imagen y texto separados). |
| `transformer_blocks.{block}.attn.add_q_proj / add_k_proj / add_v_proj / to_add_out` | 0–4 | Atención de la parte de texto en esos mismos bloques. |
| `transformer_blocks.{block}.ff.linear_in / linear_out` | 0–4 | Red feed-forward de la parte de imagen. |
| `transformer_blocks.{block}.ff_context.linear_in / linear_out` | 0–4 | Red feed-forward de la parte de texto. |
| `single_transformer_blocks.{block}.attn.to_qkv_mlp_proj / to_out` | `start 0, end 20` → bloques 0–19 | Bloques "simples", donde imagen y texto ya van juntos. |

(`end` no se incluye: `start 0, end 5` significa bloques 0, 1, 2, 3 y 4.)

| Campo | Valor | Qué significa | Si lo subes / bajas |
|---|---|---|---|
| `rank` | `8` | Tamaño de las matrices LoRA: cuánta "capacidad" tiene el estilo. | 16 o 32: puede captar más detalle del estilo, archivo más grande y más riesgo de sobreajuste. 4: más ligero y más sutil. |

## 6. Guardado y monitoreo

| Campo | Valor | Qué significa |
|---|---|---|
| `checkpoint.output_path` | `runs/lora` | Carpeta donde se guardan los checkpoints (`runs/lora/checkpoints/0000236_checkpoint.zip`, etc.). |
| `checkpoint.save_frequency` | `4` | Guarda un checkpoint cada 4 pasos. Cada ZIP trae el adaptador, el estado del optimizador y la posición del dataset, así que se puede **reanudar**. Más bajo = más seguro ante cortes, pero ocupa más disco (~133 MB cada uno). |
| `monitoring.plot_frequency` | `4` | Cada 4 pasos actualiza la gráfica de la pérdida (loss). |
| `monitoring.generate_image_frequency` | `4` | Cada 4 pasos genera una imagen de validación para ver cómo va el estilo (es parte de por qué cada paso tarda). Subirlo acelera el entrenamiento. |

## Comandos útiles

```bash
# Entrenar desde cero
./scripts/run_train.sh

# Reanudar desde un checkpoint (comprobar antes con --dry-run)
.venv/bin/mflux-train --resume runs/lora/checkpoints/0000236_checkpoint.zip --dry-run
.venv/bin/mflux-train --resume runs/lora/checkpoints/0000236_checkpoint.zip
```

Para usar el resultado, extrae `NNNNNNN_adapter.safetensors` del ZIP a `models/`
(la interfaz también lo hace sola si `models/` está vacía).

## Resultado del entrenamiento (12 épocas, 264 pasos)

- **Duración:** unas 7.5 h en total (45 min + 6 h 47 min reanudado) en el Mac de 24 GB (la mayor parte se va en las imágenes de vista previa cada 4 pasos).
- **Pérdida (loss) media por época:** 0.18 en la época 1, entre 0.17 y 0.19 a la mitad, 0.15 en las épocas 10–11 y 0.19 en la 12. Es muy ruidosa
  (cada paso usa una sola imagen y un nivel de ruido al azar), así que sirve poco para elegir el checkpoint; las vistas previas sirven más.
- **Evolución del estilo (vistas previas):** desde la época 1 ya hay cabeza grande, ojos grandes y rubor; hacia la época 2 aparecen deformaciones
  (cara, colores); entre las épocas 6 y 10 el estilo es estable y limpio; **desde el paso ~244 (época 11) se sobreajusta**: cambian los colores a azul
  y en los pasos 256–264 la imagen se convierte en un fondo lleno de bocetos pequeños, como una hoja de stickers.
- **Checkpoint elegido:** `0000236` (época ~10.7), que está en `models/0000236_adapter.safetensors`. Se conservan también 132, 200 y 264 en `runs/lora/checkpoints/`.
- **Para el próximo entrenamiento:** bastan ~10 épocas (220 pasos), o bajar `learning_rate` a 5e-5 si se quieren 12; y subir `generate_image_frequency` para que sea más rápido.
