# Proyecto 3 — Reconocimiento de rostros con CNN desde cero

Detección de rostros con **Haar Cascade (Viola–Jones)** + clasificación con una **CNN propia en TensorFlow/Keras** (sin pesos preentrenados), y reconocimiento en vivo con la cámara.

## Personas

| Carpeta | Nombre | Videos |
|---|---|---|
| `erick_autos_caa` | Erick Autos CAA | 20 |
| `majo_blasquezz` | Majo Blasquezz | 20 |
| `miamigodinero` | Mi Amigo Dinero | 20 |
| `new3sc` | New3SC | 20 |
| `ivan` | Iván | 1 video dividido en 8 tramos (1,234 rostros) |
| `desconocido` | No reconocido | LFW + videos ajenos + fondos (rechazo) |

## Estructura

```
src/
  camara.py               Reconocimiento en vivo (lo principal)
  capturar_webcam.py      Graba a una persona con la webcam para entrenar
  cnn_model.py            Arquitectura de la CNN
  aumentos.py             Aumento de datos (B/N, luz, desenfoque, baja resolución, oclusión…)
  extract_faces.py        Extrae rostros de data/videos/<persona>/ con Haar
  agregar_persona.py      Agrega una persona nueva desde 1+ videos (los divide en tramos)
  prepare_unknown_faces.py  Arma la clase "desconocido"
  train_cnn.py            Entrena, evalúa en test y genera gráficas
  evaluar_robustez.py     Exactitud con B/N, oscuro, luz cálida/fría, sombra, borroso…
  labels.json             Clases y nombres visibles
models/                   face_classifier.keras + class_names.json (umbrales y centroides)
reports/                  Métricas y gráficas
data/videos, data/faces   Videos y recortes 96x96 (no se suben a Git)
_archivo/                 Scripts anteriores de cámara y predicción de imagen/video
```

## Uso

```bash
cd "Inteligencia Artificial/Proyecto 03 - Clasificación de rostros/FaceCNN"
source .venv/bin/activate

python src/camara.py            # [Q] o ESC para salir
python src/camara.py --espejo   # imagen tipo espejo
python src/camara.py --diagnostico   # muestra clase, confianza, similitudes y qué filtro rechaza
python src/camara.py --confianza 0.6 # umbral de confianza más bajo (más permisivo)
```

Los nombres se dibujan con PIL, así que los acentos (Iván) se ven bien.

La cámara muestra arriba el nombre de la persona o "Nadie reconocido". Para confirmar a alguien:
1. La clase predicha no es "desconocido".
2. La confianza es ≥ 72% y el margen ≥ 22%.
3. El embedding se parece al de esa persona (similitud coseno).
4. Hay ~6 detecciones consistentes en 0.9 s (anti-parpadeo); el nombre se mantiene 1.8 s.

## Agregar una persona y reentrenar

```bash
# 1. Graba con la webcam (o pon sus videos en data/videos/<clase>/)
python src/capturar_webcam.py --clase ivan --segundos 60
python src/agregar_persona.py --clase ivan --nombre "Iván" --segmentos 8 --cada 2
# 2. Reentrenar (~1 min/época en CPU)
python src/train_cnn.py --epochs 80
# 3. Validar con distintas iluminaciones
python src/evaluar_robustez.py
```

Para regenerar todo desde cero: `extract_faces.py --clean` (4 personas), luego `prepare_unknown_faces.py` y `agregar_persona.py`, en ese orden.

## Resultados (23 videos/tramos de test nunca vistos, 1,673 rostros)

- Exactitud por fotograma: **95.6%**; por video: **23/23**. En blanco y negro: **95.8%**.
- Iván: **99.3%** en color y en B/N, 94% en escena oscura.
- Con las compuertas de la cámara: acepta al 94.3% de los conocidos (94.0% en B/N) y rechaza al **99.7%** de los desconocidos.

| Condición | Exactitud |
|---|---:|
| Original | 95.6% |
| Blanco y negro | 95.8% |
| Oscuro | 93.1% |
| Sobreexpuesto | 94.7% |
| Luz cálida / fría | 95.6% / 96.0% |
| Sombra lateral | 95.8% |
| Desenfoque / 32 px | 96.1% / 96.3% |
| B/N + oscuro | 93.8% |

Nota: el test de Iván usa otros tramos del mismo video (mismo cuarto y ropa). Para una validación más exigente, conviene grabar un segundo video en otro lugar.

Versiones anteriores: `models/face_classifier_anterior.keras` (v1, sin aumentos de B/N) y `models/face_classifier_v2_4personas.keras` (v2, 4 personas), con sus `class_names_*.json`; READMEs en `README_anterior.md` y `README_v2.md`.
