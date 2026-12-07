# Práctica 09 — Visión por Color y Seguimiento de Objetos con OpenCV

**Fuente en IA.io:**
- *Visión por color (OpenCV)* (`https://ealcaraz85.github.io/IA.io/#org52aaefd`)
- *Segmentación de Color* (`https://ealcaraz85.github.io/IA.io/#orgde617d9`)

## Objetivo

Aplicar conversión **BGR → HSV**, umbralización con `cv2.inRange`, limpieza morfológica (`erode` + `dilate`), detección de contornos (`cv2.findContours`) y seguimiento de trayectoria por círculo mínimo envolvente (`cv2.minEnclosingCircle`), funcionando tanto en modo reproducible sin cámara como con cámara en vivo (`--camara`).

## Actividades incluidas

1. **Segmentación multi-color en espacio HSV:** Uso de los rangos del curso para verde `(35, 40, 40)–(95, 255, 255)`, azul `(100, 150, 0)–(140, 255, 255)` y rojo (manejo de doble rango en torno a $H = 0^\circ / 180^\circ$) sobre una escena sintética con ruido realista.
2. **Filtrado morfológico y extracción de contornos:** Eliminación de ruido puntual con erosión y dilatación, cálculo de centroide, radio y recorte automático (`recorte_objeto_azul.png`).
3. **Seguimiento por color en secuencia de 20 cuadros:** Rastreo cuadro a cuadro de un objeto azul en movimiento frente a distractores de otros colores, midiendo el error de rastreo en píxeles (RMSE).
4. **Modo opcional de cámara en vivo:** `--camara` abre `cv2.VideoCapture(0)` para probar el seguimiento en tiempo real.

## Cómo ejecutar

```bash
cd "Inteligencia Artificial/Practicas/Practica 09 - Vision por Color OpenCV"
# Modo reproducible sin cámara (genera imágenes y métricas)
../.venv/bin/python practica.py

# Opcional: modo interactivo con webcam (salir con 'q')
../.venv/bin/python practica.py --camara
```

## Salidas generadas

- `salidas/segmentacion_hsv_colores.png` — Escena original y máscaras HSV (verde, azul y rojo).
- `salidas/seguimiento_trayectoria.png` — Trayectoria real vs estimada por OpenCV y recorte detectado.
- `salidas/recorte_objeto_azul.png` — Recorte automático del objeto rastreado.
- `salidas/resumen.json` — Detecciones por color y precisión del seguimiento (RMSE en píxeles).
