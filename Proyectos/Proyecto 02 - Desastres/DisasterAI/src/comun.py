"""Valores y funciones que comparten varios scripts del proyecto (no usa TensorFlow).

Están en un solo lugar para que todos los scripts usen exactamente lo mismo: las mismas rutas,
las mismas clases, el mismo tamaño de imagen y el mismo preprocesamiento. Si cambias algo aquí,
cambia en todo el proyecto.

Secciones:
  1. Rutas del proyecto
  2. Tamaño de las imágenes
  3. Clases de cada modelo
  4. TTA (test-time augmentation)
  5. Detección en video (la usan analizar_video.py y tiempo_real.py)
  6. Funciones de imagen
  7. Funciones de datos
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# =====================================================================================================
# 1. RUTAS DEL PROYECTO
# =====================================================================================================
CARPETA_PROYECTO = Path(__file__).resolve().parents[1]        # .../DisasterAI
CARPETA_DATASETS = CARPETA_PROYECTO.parent / "Dataset"        # .../Proyecto 02 - Desastres/Dataset
CARPETA_CACHE = CARPETA_PROYECTO / "cache"                    # imágenes ya reducidas, en archivos .npz
CARPETA_MODELOS = CARPETA_PROYECTO / "models"                 # modelos entrenados (.keras + .json de clases)
CARPETA_TABLAS = CARPETA_PROYECTO / "reports" / "tables"      # métricas en JSON / CSV
CARPETA_REPORTES = CARPETA_PROYECTO / "reports"

# =====================================================================================================
# 2. TAMAÑO DE LAS IMÁGENES
# =====================================================================================================
# Todas las imágenes (frames de dron, fotos de MEDIC, dataset propio) se guardan en la caché con el mismo
# tamaño y la misma proporción 16:9 de los videos. La red luego las reduce a su propio tamaño de entrada.
ALTO_CACHE = 144
ANCHO_CACHE = 256
PROPORCION_16_9 = 16 / 9

# =====================================================================================================
# 3. CLASES DE CADA MODELO
# =====================================================================================================
# El orden importa: es el índice de la salida de la red. Los índices 0-3 son iguales en los tres modelos.
CLASES_4 = ["earthquake", "flood", "tornado", "wildfire"]                         # cnn_mejorada (solo dron)
NOMBRES_4 = ["terremoto", "inundación", "tornado", "incendio"]

CLASES_6 = ["earthquake", "flood", "storm", "fire", "landslide", "no_disaster"]   # cnn_6clases (dron + MEDIC)
NOMBRES_6 = ["terremoto", "inundación", "tornado/huracán", "incendio", "deslave", "sin desastre"]

CLASES_7 = CLASES_6 + ["tsunami"]                                                  # cnn_7clases (+ dataset propio)
NOMBRES_7 = NOMBRES_6 + ["tsunami"]

# =====================================================================================================
# 4. TTA (TEST-TIME AUGMENTATION)
# =====================================================================================================
# Al predecir se promedian 3 versiones de cada imagen: la original, su espejo horizontal y un recorte al
# centro. El recorte es el 85% del alto y del ancho de la imagen de 144x256 (122x218 píxeles), igual que
# el recorte aleatorio que se usa al entrenar.
FILAS_RECORTE_TTA = slice(11, 133)       # 144 * 0.85 ≈ 122 filas, centradas
COLUMNAS_RECORTE_TTA = slice(19, 237)    # 256 * 0.85 ≈ 218 columnas, centradas

# =====================================================================================================
# 5. DETECCIÓN EN VIDEO (analizar_video.py y tiempo_real.py usan estos mismos valores)
# =====================================================================================================
FPS_MOVIMIENTO = 10.0          # veces por segundo que se miden cortes de escena y vibración
FPS_CNN = 2.0                  # veces por segundo que se clasifica un frame con la CNN
TAMANO_GRIS = (320, 180)       # (ancho, alto) del frame en gris para medir movimiento

# Cortes de escena
UMBRAL_CORTE = 0.5             # correlación de histogramas de color bajo la cual hay corte
PICO_DIFERENCIA = 40           # diferencia media de gris (0-255) entre frames seguidos para un "pico"
PICO_VECES_VECINOS = 2.0       # el pico debe ser este múltiplo de la diferencia de antes y de después
SEPARACION_MIN_CORTES_S = 1.0  # cortes más cercanos que esto se juntan (flashes, transiciones)
IGNORAR_TRAS_CORTE_S = 0.35    # tras un corte la sacudida no se cuenta (el salto de imagen no es temblor)

# Vibración de cámara (sismos)
UMBRAL_VIBRACION_PX = 10.0     # sacudida (px en la imagen de 320 de ancho, en 0.1 s) que cuenta como fuerte
VENTANA_VIBRACION_S = 2.0      # ventana en la que se mide el temblor
FRACCION_VIBRACION = 0.6       # fracción de la ventana con sacudida fuerte para marcar terremoto

# Decisión por escena
UMBRAL_CONFIANZA = 0.45        # bajo esta probabilidad promedio la escena se marca "poco seguro"

# Bordes negros
UMBRAL_BORDE_NEGRO = 25        # brillo (0-255) bajo el cual una fila/columna se considera barra negra

# Colores de cada etiqueta para dibujar (OpenCV usa BGR)
COLORES_BGR = {"terremoto": (40, 40, 220), "inundación": (220, 120, 30), "tornado": (120, 120, 120),
               "tornado/huracán": (120, 120, 120), "incendio": (0, 140, 255), "deslave": (40, 90, 140),
               "sin desastre": (90, 200, 90), "tsunami": (160, 60, 0)}
SIN_ACENTO = str.maketrans("áéíóúñÁÉÍÓÚÑ", "aeiounAEIOUN")   # OpenCV no dibuja acentos


# =====================================================================================================
# 6. FUNCIONES DE IMAGEN
# =====================================================================================================
def recortar_a_16x9(imagen: Image.Image) -> np.ndarray:
    """Recorta al centro una imagen PIL (RGB) a proporción 16:9 y la reduce a 144x256 (como en la caché)."""
    ancho, alto = imagen.size
    if ancho / alto > PROPORCION_16_9:                       # más ancha que 16:9: se quitan los lados
        nuevo_ancho = alto * 16 // 9
        x0 = (ancho - nuevo_ancho) // 2
        imagen = imagen.crop((x0, 0, x0 + nuevo_ancho, alto))
    else:                                                    # más alta que 16:9: se quita arriba y abajo
        nuevo_alto = ancho * 9 // 16
        y0 = (alto - nuevo_alto) // 2
        imagen = imagen.crop((0, y0, ancho, y0 + nuevo_alto))
    return np.asarray(imagen.resize((ANCHO_CACHE, ALTO_CACHE), Image.BILINEAR))


def vistas_tta(lote: np.ndarray) -> list[np.ndarray]:
    """Las 3 vistas de un lote (N, alto, ancho, 3) que se promedian en la TTA: original, espejo y recorte."""
    return [lote, lote[:, :, ::-1], lote[:, FILAS_RECORTE_TTA, COLUMNAS_RECORTE_TTA]]


def quitar_bordes(imagen: np.ndarray, umbral: int = UMBRAL_BORDE_NEGRO) -> np.ndarray:
    """Recorta barras negras (videos verticales o con bordes) para no confundir a la CNN.

    Una fila o columna es borde solo si casi todos sus píxeles son negros (percentil 95 bajo el umbral):
    así no se recortan escenas oscuras de noche, solo las barras de verdad.
    """
    reducida = cv2.resize(imagen, (imagen.shape[1] // 4, imagen.shape[0] // 4), interpolation=cv2.INTER_AREA)
    brillo = reducida.max(axis=2)
    escala_filas = imagen.shape[0] / brillo.shape[0]
    escala_columnas = imagen.shape[1] / brillo.shape[1]
    filas = (np.where(np.percentile(brillo, 95, axis=1) > umbral)[0] * escala_filas).astype(int)
    columnas = (np.where(np.percentile(brillo, 95, axis=0) > umbral)[0] * escala_columnas).astype(int)
    if len(filas) == 0 or len(columnas) == 0:
        return imagen
    filas = np.array([filas[0], min(filas[-1] + int(escala_filas), imagen.shape[0] - 1)])
    columnas = np.array([columnas[0], min(columnas[-1] + int(escala_columnas), imagen.shape[1] - 1)])
    # Si el recorte dejaría menos del 30% de la imagen, probablemente es una escena oscura: no se recorta.
    if filas[1] - filas[0] < imagen.shape[0] * 0.3 or columnas[1] - columnas[0] < imagen.shape[1] * 0.3:
        return imagen
    return imagen[filas[0]:filas[1] + 1, columnas[0]:columnas[1] + 1]


def frame_a_entrada(imagen: np.ndarray) -> np.ndarray:
    """Frame de video (RGB, ya sin bordes) -> 144x256 recortado al centro a 16:9, como en el entrenamiento."""
    alto, ancho = imagen.shape[:2]
    if ancho / alto > PROPORCION_16_9:
        nuevo_ancho = alto * 16 // 9
        x0 = (ancho - nuevo_ancho) // 2
        imagen = imagen[:, x0:x0 + nuevo_ancho]
    elif ancho / alto < PROPORCION_16_9:
        nuevo_alto = ancho * 9 // 16
        y0 = (alto - nuevo_alto) // 2
        imagen = imagen[y0:y0 + nuevo_alto]
    return cv2.resize(imagen, (ANCHO_CACHE, ALTO_CACHE), interpolation=cv2.INTER_AREA)


def histograma_color(frame_bgr: np.ndarray) -> np.ndarray:
    """Histograma de tono y saturación (32x16) normalizado; dos frames de la misma escena se parecen."""
    hsv = cv2.cvtColor(cv2.resize(frame_bgr, (160, 90)), cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 16], [0, 180, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def a_gris(frame_bgr: np.ndarray) -> np.ndarray:
    """Frame reducido a 320x180 en escala de gris (uint8), para medir movimiento y cortes."""
    reducido = cv2.resize(frame_bgr, TAMANO_GRIS, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(reducido, cv2.COLOR_BGR2GRAY)


# =====================================================================================================
# 7. FUNCIONES DE DATOS
# =====================================================================================================
def cargar_npz(ruta: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lee un .npz de la caché: imágenes X (uint8), etiquetas y (int32) y origen vid (video o grupo)."""
    datos = np.load(ruta)
    return datos["X"], datos["y"].astype(np.int32), datos["vid"]


def exactitud_por_video(probabilidades: np.ndarray, y: np.ndarray, videos: np.ndarray):
    """Votación por video: promedia las probabilidades de todos los frames de cada video.

    Regresa (videos, etiqueta real de cada video, etiqueta predicha de cada video).
    """
    lista_videos = np.unique(videos)
    y_video = np.array([y[videos == v][0] for v in lista_videos])
    pred_video = np.array([probabilidades[videos == v].mean(0).argmax() for v in lista_videos])
    return lista_videos, y_video, pred_video
