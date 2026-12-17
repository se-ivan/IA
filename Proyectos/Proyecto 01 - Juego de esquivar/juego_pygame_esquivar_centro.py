#!/usr/bin/env python3
"""Juego de esquivar: movimiento en 8 direcciones, registro de datos y modo automático.

Las constantes (tamaños, velocidades, colores, etc.) están en configuracion.py.
"""

from __future__ import annotations

import csv
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pygame

from caracteristicas import NOMBRES_CARACTERISTICAS, calcular_caracteristicas
from configuracion import (
    ACCION_A_DIRS,
    ACCION_ARRIBA_IZQUIERDA,
    ACCION_QUIETO,
    ACCIONES,
    ALTO_BASE,
    ALTO_MINIMO_VENTANA,
    ANCHO_BASE,
    ANCHO_MINIMO_VENTANA,
    ARCHIVOS_MODELO,
    CARPETA_DATOS,
    CARPETA_MODELOS,
    CARPETA_VERSIONES,
    COLOR_AMARILLO,
    COLOR_BLANCO,
    COLOR_BORDE_PERSEGUIDOR,
    COLOR_FONDO,
    COLOR_GRIS,
    COLOR_NEGRO,
    COLOR_PELOTA,
    COLOR_PERSEGUIDOR,
    COLOR_SIN_IMAGEN,
    COLOR_TINTE_PELOTA_2,
    COLUMNAS_CSV,
    DIRS_A_ACCION,
    FACTOR_ESCALA,
    FOTOGRAMAS_POR_CUADRO_ANIMACION,
    FOTOGRAMAS_POR_DECISION,
    FPS,
    FRACCION_PANTALLA,
    JUGADOR_ALTO,
    JUGADOR_ANCHO,
    JUGADOR_VELOCIDAD,
    JUGADOR_VELOCIDAD_MINIMA,
    LETRA,
    MARGEN_PARED,
    MARGEN_VENTANA_X,
    MARGEN_VENTANA_Y,
    NOMBRES_MODELO,
    NUMERO_PELOTAS,
    PELOTA_LADO,
    PELOTA_MARGEN_APARICION,
    PELOTA_VX_MAX,
    PELOTA_VX_MIN,
    PELOTA_VY_MAX,
    PELOTA_VY_MINIMA,
    PELOTA_VY_RESPALDO,
    PELOTA_X_DERECHA,
    PELOTA_X_IZQUIERDA,
    PERSEGUIDOR_DISTANCIA_INICIAL,
    PERSEGUIDOR_RADIO,
    PERSEGUIDOR_VELOCIDAD,
    TAMANO_LETRA,
    TAMANO_LETRA_CHICA,
    VERSION_FORMATO_MODELO,
)

CARPETA_PROYECTO = os.path.dirname(os.path.abspath(__file__))


# ==========================================================================
# Utilidades
# ==========================================================================
def dirs_a_accion(dx: int, dy: int) -> int:
    return DIRS_A_ACCION.get((dx, dy), ACCION_QUIETO)


def accion_a_dirs(accion: int) -> Tuple[int, int]:
    return ACCION_A_DIRS.get(accion, (0, 0))


def tamano_ventana() -> Tuple[int, int]:
    pygame.display.init()
    info = pygame.display.Info()
    ancho_pantalla = info.current_w or ANCHO_BASE
    alto_pantalla = info.current_h or ALTO_BASE
    ancho = min(max(ANCHO_BASE, int(ancho_pantalla * FRACCION_PANTALLA)),
                max(ANCHO_MINIMO_VENTANA, ancho_pantalla - MARGEN_VENTANA_X))
    alto = min(max(ALTO_BASE, int(alto_pantalla * FRACCION_PANTALLA)),
               max(ALTO_MINIMO_VENTANA, alto_pantalla - MARGEN_VENTANA_Y))
    return ancho, alto


def listar_modelos_guardados(base: str) -> List[Tuple[str, str, str]]:
    """Devuelve (versión, tipo, ruta) de cada modelo guardado, del más nuevo al más viejo.

    La versión "actual" es la copia en modelos/ del último entrenamiento.
    """
    lista: List[Tuple[str, str, str]] = []
    for tipo, archivo in ARCHIVOS_MODELO.items():
        ruta = os.path.join(base, CARPETA_MODELOS, archivo)
        if os.path.isfile(ruta):
            lista.append(("actual", tipo, ruta))
    carpeta = os.path.join(base, CARPETA_VERSIONES)
    if os.path.isdir(carpeta):
        versiones = [v for v in os.listdir(carpeta) if os.path.isdir(os.path.join(carpeta, v))]
        versiones.sort(key=lambda v: os.path.getmtime(os.path.join(carpeta, v)), reverse=True)
        for version in versiones:
            for tipo, archivo in ARCHIVOS_MODELO.items():
                ruta = os.path.join(carpeta, version, archivo)
                if os.path.isfile(ruta):
                    lista.append((version, tipo, ruta))
    return lista


# ==========================================================================
# Datos y objetos del juego
# ==========================================================================
@dataclass
class Sample:
    """Una fila del CSV: el estado del juego y la tecla que presionaste."""

    ball1_dx: float
    ball1_dy: float
    ball1_vx: float
    ball1_vy: float
    ball2_dx: float
    ball2_dy: float
    ball2_vx: float
    ball2_vy: float
    chase_dx: float
    chase_dy: float
    player_x: float
    player_y: float
    move_dx: int
    move_dy: int
    accion: int
    episodio: int
    frame: int = 0
    ancho: int = 0
    alto: int = 0
    termino_en_choque: int = 0


@dataclass
class Pelota:
    rect: pygame.Rect
    vx: float
    vy: float


@dataclass
class Perseguidor:
    x: float
    y: float
    radio: float
    velocidad: float

    def hitbox(self) -> pygame.Rect:
        r = int(self.radio)
        return pygame.Rect(int(self.x) - r, int(self.y) - r, r * 2, r * 2)


# ==========================================================================
# Juego
# ==========================================================================
class Juego:
    # ---- inicio ----
    def __init__(self, tamano: Optional[Tuple[int, int]] = None) -> None:
        pygame.init()
        self.w, self.h = tamano or tamano_ventana()
        self._ventana = (self.w, self.h)
        self.pantalla = pygame.display.set_mode(self._ventana)
        pygame.display.set_caption("Esquivar pelotas")
        self._pantalla_completa = False

        # Tamaños y velocidades según el tamaño de la ventana
        self.escala = max(1.0, min(self.w / ANCHO_BASE, self.h / ALTO_BASE) * FACTOR_ESCALA)
        self.velocidad_jugador = max(JUGADOR_VELOCIDAD_MINIMA, int(JUGADOR_VELOCIDAD * self.escala))
        self.tamano_jugador = (int(JUGADOR_ANCHO * self.escala), int(JUGADOR_ALTO * self.escala))
        self.tamano_pelota = (int(PELOTA_LADO * self.escala), int(PELOTA_LADO * self.escala))

        self.fuente = pygame.font.SysFont(LETRA, int(TAMANO_LETRA * self.escala))
        self.fuente_chica = pygame.font.SysFont(LETRA, int(TAMANO_LETRA_CHICA * self.escala))
        self._cargar_imagenes()

        # Estado general
        self.corriendo = True
        self.modo_auto = False

        # Datos registrados
        self.datos: List[Sample] = []
        self.exportados = 0  # filas de self.datos ya guardadas en disco
        self.archivos_sesion: List[str] = []  # CSV guardados desde la última M
        self.cuenta = {"total": 0, "quieto": 0, "diag": 0, "borde": 0}

        # Partida actual
        self.inicio_episodio = 0  # índice en self.datos donde empieza la partida
        self.supervivencia: List[int] = []  # fotogramas vividos por partida
        self.episodio = 0
        self.colisiones = 0
        self.frames_vivos = 0
        self.cuadro_animacion = 0
        self.contador_animacion = 0

        # Modelo cargado
        self.modelo = None
        self.modelo_entrenado = False
        self.modelo_tipo = "mlp"
        self.modelo_ruta: Optional[str] = None  # None = la versión "actual"
        self.modelo_nombre_version = "actual"
        self.n_caracteristicas = len(NOMBRES_CARACTERISTICAS)  # los modelos viejos usan menos
        self.direccion_auto = (0, 0)  # última dirección que eligió el modelo
        self.fotogramas_hasta_decidir = 0
        self.evitar_paredes = True  # se lee del modelo: False si tú empujabas contra las paredes

        self.jugador = pygame.Rect(0, 0, *self.tamano_jugador)
        self.pelotas: List[Pelota] = []
        self.perseguidor: Optional[Perseguidor] = None
        self._reset()

    def _cargar_imagenes(self) -> None:
        def cargar(ruta: str, tamano: Tuple[int, int], color=COLOR_SIN_IMAGEN) -> pygame.Surface:
            try:
                imagen = pygame.image.load(ruta).convert_alpha()
                return pygame.transform.smoothscale(imagen, tamano)
            except Exception:
                superficie = pygame.Surface(tamano, pygame.SRCALPHA)
                superficie.fill((*color, 255))
                return superficie

        sprites = os.path.join(CARPETA_PROYECTO, "assets", "sprites")
        fondos = os.path.join(CARPETA_PROYECTO, "assets", "game")
        self.cuadros_jugador = [
            cargar(os.path.join(sprites, f"mono_frame_{i}.png"), self.tamano_jugador) for i in (1, 2, 3, 4)
        ]
        self.imagen_pelota = cargar(os.path.join(sprites, "purple_ball.png"), self.tamano_pelota, COLOR_PELOTA)
        self.imagen_pelota2 = self.imagen_pelota.copy()
        self.imagen_pelota2.fill(COLOR_TINTE_PELOTA_2, special_flags=pygame.BLEND_RGBA_ADD)
        self.fondo = cargar(os.path.join(fondos, "fondo2.png"), (self.w, self.h), COLOR_FONDO)

    # ---- partida ----
    def _reset(self) -> None:
        """Empieza una partida nueva: jugador al centro, pelotas y perseguidor al azar."""
        self.episodio += 1
        self.inicio_episodio = len(self.datos)
        self.jugador.center = (self.w // 2, self.h // 2)
        self.frames_vivos = 0
        self.direccion_auto = (0, 0)
        self.fotogramas_hasta_decidir = 0

        self.pelotas.clear()
        for i in range(NUMERO_PELOTAS):
            lado = -1 if i % 2 == 0 else 1  # una sale por la izquierda, otra por la derecha
            x = int(self.w * PELOTA_X_IZQUIERDA) if lado < 0 else int(self.w * PELOTA_X_DERECHA)
            y = random.randint(PELOTA_MARGEN_APARICION, self.h - PELOTA_MARGEN_APARICION)
            vx = random.uniform(PELOTA_VX_MIN, PELOTA_VX_MAX) * self.escala * lado
            vy = random.uniform(-PELOTA_VY_MAX, PELOTA_VY_MAX) * self.escala
            if abs(vy) < PELOTA_VY_MINIMA * self.escala:
                vy = PELOTA_VY_RESPALDO * self.escala * (1 if i % 2 == 0 else -1)
            self.pelotas.append(Pelota(pygame.Rect(x, y, *self.tamano_pelota), vx, vy))

        angulo = random.uniform(0, math.tau)
        distancia = min(self.w, self.h) * PERSEGUIDOR_DISTANCIA_INICIAL
        self.perseguidor = Perseguidor(
            x=self.w / 2 + math.cos(angulo) * distancia,
            y=self.h / 2 + math.sin(angulo) * distancia,
            radio=PERSEGUIDOR_RADIO * self.escala,
            velocidad=PERSEGUIDOR_VELOCIDAD * self.escala,
        )

    # ---- movimiento ----
    def _dir_teclado(self, teclas) -> Tuple[int, int]:
        dx = dy = 0
        if teclas[pygame.K_LEFT] or teclas[pygame.K_a]:
            dx -= 1
        if teclas[pygame.K_RIGHT] or teclas[pygame.K_d]:
            dx += 1
        if teclas[pygame.K_UP] or teclas[pygame.K_w]:
            dy -= 1
        if teclas[pygame.K_DOWN] or teclas[pygame.K_s]:
            dy += 1
        return max(-1, min(1, dx)), max(-1, min(1, dy))

    def _mover_jugador(self, dx: int, dy: int) -> None:
        self.jugador.x += dx * self.velocidad_jugador
        self.jugador.y += dy * self.velocidad_jugador
        self.jugador.clamp_ip(self.pantalla.get_rect())

    def _mover_pelotas(self) -> None:
        for pelota in self.pelotas:
            pelota.rect.x += int(pelota.vx)
            pelota.rect.y += int(pelota.vy)
            if pelota.rect.left <= 0 or pelota.rect.right >= self.w:
                pelota.vx *= -1
                pelota.rect.x = max(0, min(pelota.rect.x, self.w - pelota.rect.w))
            if pelota.rect.top <= 0 or pelota.rect.bottom >= self.h:
                pelota.vy *= -1
                pelota.rect.y = max(0, min(pelota.rect.y, self.h - pelota.rect.h))

    def _mover_perseguidor(self) -> None:
        assert self.perseguidor is not None
        dx = self.jugador.centerx - self.perseguidor.x
        dy = self.jugador.centery - self.perseguidor.y
        distancia = math.hypot(dx, dy) or 1.0
        self.perseguidor.x += self.perseguidor.velocidad * dx / distancia
        self.perseguidor.y += self.perseguidor.velocidad * dy / distancia
        radio = self.perseguidor.radio
        self.perseguidor.x = max(radio, min(self.w - radio, self.perseguidor.x))
        self.perseguidor.y = max(radio, min(self.h - radio, self.perseguidor.y))

    def _colision(self) -> bool:
        assert self.perseguidor is not None
        if self.jugador.colliderect(self.perseguidor.hitbox()):
            return True
        return any(self.jugador.colliderect(pelota.rect) for pelota in self.pelotas)

    # ---- datos ----
    def _datos_pelota(self, pelota: Pelota) -> Tuple[float, float, float, float]:
        return (
            float(pelota.rect.centerx - self.jugador.centerx),
            float(pelota.rect.centery - self.jugador.centery),
            float(pelota.vx),
            float(pelota.vy),
        )

    def construir_sample(self, move_dx: int, move_dy: int) -> Sample:
        assert self.perseguidor is not None
        valores: List[float] = []
        for i in range(2):
            if i < len(self.pelotas):
                valores.extend(self._datos_pelota(self.pelotas[i]))
            else:
                valores.extend([0.0, 0.0, 0.0, 0.0])
        return Sample(
            ball1_dx=valores[0],
            ball1_dy=valores[1],
            ball1_vx=valores[2],
            ball1_vy=valores[3],
            ball2_dx=valores[4],
            ball2_dy=valores[5],
            ball2_vx=valores[6],
            ball2_vy=valores[7],
            chase_dx=float(self.perseguidor.x - self.jugador.centerx),
            chase_dy=float(self.perseguidor.y - self.jugador.centery),
            player_x=float(self.jugador.centerx),
            player_y=float(self.jugador.centery),
            move_dx=int(move_dx),
            move_dy=int(move_dy),
            accion=dirs_a_accion(move_dx, move_dy),
            episodio=self.episodio,
            frame=self.frames_vivos,
            ancho=self.w,
            alto=self.h,
        )

    def registrar(self, move_dx: int, move_dy: int) -> None:
        muestra = self.construir_sample(move_dx, move_dy)
        self.datos.append(muestra)
        self.cuenta["total"] += 1
        self.cuenta["quieto"] += muestra.accion == ACCION_QUIETO
        self.cuenta["diag"] += muestra.accion >= ACCION_ARRIBA_IZQUIERDA
        self.cuenta["borde"] += (
            min(muestra.player_x, self.w - muestra.player_x) < self.w * MARGEN_PARED
            or min(muestra.player_y, self.h - muestra.player_y) < self.h * MARGEN_PARED
        )

    def marcar_choque(self) -> None:
        """Marca las muestras de la partida actual como 'terminó en choque'."""
        for muestra in self.datos[self.inicio_episodio:]:
            muestra.termino_en_choque = 1

    def exportar_csv(self) -> str:
        """Guarda las filas nuevas en datos/partida_FECHA.csv sin borrar nada."""
        nuevas = self.datos[self.exportados:]
        if not nuevas:
            return "No hay datos nuevos que guardar."
        carpeta = os.path.join(CARPETA_PROYECTO, CARPETA_DATOS)
        os.makedirs(carpeta, exist_ok=True)
        sello = time.strftime("partida_%Y%m%d_%H%M%S")
        nombre, numero = f"{sello}.csv", 2
        while os.path.exists(os.path.join(carpeta, nombre)):
            nombre, numero = f"{sello}_{numero}.csv", numero + 1
        ruta = os.path.join(carpeta, nombre)
        with open(ruta, "w", newline="", encoding="utf-8") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS_CSV)
            escritor.writeheader()
            for muestra in nuevas:
                escritor.writerow(asdict(muestra))
        self.exportados = len(self.datos)
        self.archivos_sesion.append(ruta)
        return f"Guardado {CARPETA_DATOS}/{nombre} ({len(nuevas)} filas)."

    # ---- modelos ----
    def entrenar_modelo(self) -> str:
        """Reentrena el MLP y el árbol sin salir del juego (tecla T)."""
        import threading

        import entrenar_modelos as em

        if len(self.datos) > self.exportados:
            self.exportar_csv()
        # Solo lo último: la sesión actual o, si no jugaste, la partida más reciente.
        csvs = [Path(p) for p in self.archivos_sesion] or em.ultimo_csv(Path(CARPETA_PROYECTO))
        if not csvs:
            return "No hay datos: presiona M y juega primero."

        # Se entrena en otro hilo para que la ventana no se congele.
        registro: List[str] = []
        resultado: dict = {}

        def trabajo() -> None:
            try:
                resultado["ok"] = em.entrenar(
                    csvs,
                    salida=Path(CARPETA_PROYECTO) / CARPETA_MODELOS,
                    validar=False,
                    log=lambda texto: registro.extend(texto.splitlines() or [""]),
                )
            except Exception as exc:  # se muestra en pantalla
                resultado["error"] = str(exc)

        hilo = threading.Thread(target=trabajo, daemon=True)
        hilo.start()
        puntos = 0
        while hilo.is_alive():
            for evento in pygame.event.get():
                if evento.type == pygame.QUIT:
                    self.corriendo = False
            puntos = (puntos + 1) % 40
            self._pantalla_texto("Entrenando...", registro + ["Entrenando" + "." * (puntos // 10)])
            pygame.time.wait(50)
        if "error" in resultado:
            return f"No se pudo entrenar: {resultado['error']}"
        version = resultado["ok"]["version_nombre"]
        mensaje = self.cargar_modelo(self.modelo_tipo)
        return f"Entrenado (versión {version}). {mensaje}"

    def cargar_modelo(self, tipo: str, ruta: Optional[str] = None, version: str = "actual") -> str:
        """Carga un modelo. Sin ``ruta`` carga la versión actual (modelos/*.joblib)."""
        if tipo not in ARCHIVOS_MODELO:
            return "Modelo no reconocido."

        self.modelo = None
        self.modelo_entrenado = False
        self.modelo_tipo = tipo
        self.modelo_ruta = ruta
        self.modelo_nombre_version = version if ruta else "actual"
        if ruta is None:
            ruta = os.path.join(CARPETA_PROYECTO, CARPETA_MODELOS, ARCHIVOS_MODELO[tipo])
        if not os.path.isfile(ruta):
            return f"No se encontró {os.path.relpath(ruta, CARPETA_PROYECTO)}. Entrena primero."

        try:
            import joblib

            paquete = joblib.load(ruta)
            if not isinstance(paquete, dict) or "modelo" not in paquete:
                return "Archivo de modelo inválido; vuelve a entrenarlo."
            if paquete.get("version") != VERSION_FORMATO_MODELO:
                return "Modelo de una versión vieja del juego; vuelve a entrenar."
            nombres = paquete.get("caracteristicas") or []
            if not nombres or nombres != NOMBRES_CARACTERISTICAS[:len(nombres)]:
                return "Las características no coinciden; vuelve a entrenar."
            if paquete.get("acciones") != ACCIONES:
                return "Las etiquetas de acciones no coinciden; vuelve a entrenar."
            modelo = paquete["modelo"]
            if not hasattr(modelo, "predict"):
                return "El archivo no contiene un clasificador válido."
        except Exception as exc:
            return f"No se pudo cargar el modelo: {exc}"

        self.modelo = modelo
        self.modelo_entrenado = True
        self.n_caracteristicas = len(nombres)
        self.evitar_paredes = bool(paquete.get("evitar_empujar_pared", True))
        return f"Cargado: {NOMBRES_MODELO[tipo]} (versión {self.modelo_nombre_version})"

    def decision_auto(self) -> Tuple[int, int]:
        """El modelo elige la dirección cada FOTOGRAMAS_POR_DECISION y la mantiene entre decisiones."""
        if not self.modelo_entrenado or self.modelo is None:
            return 0, 0
        if self.fotogramas_hasta_decidir > 0:
            self.fotogramas_hasta_decidir -= 1
            return self.direccion_auto
        self.fotogramas_hasta_decidir = FOTOGRAMAS_POR_DECISION - 1

        muestra = self.construir_sample(0, 0)
        entrada = calcular_caracteristicas(asdict(muestra), self.w, self.h, self.direccion_auto)
        probabilidades = self.modelo.predict_proba(entrada[:, :self.n_caracteristicas])[0]
        self.direccion_auto = self._elegir_direccion(probabilidades)
        return self.direccion_auto

    def _elegir_direccion(self, probabilidades) -> Tuple[int, int]:
        """La acción más probable; si empuja contra una pared, se desliza o usa la siguiente."""
        for indice in np.argsort(-probabilidades, kind="stable"):
            if probabilidades[indice] <= 0:
                break
            accion = int(self.modelo.classes_[indice])
            if accion not in ACCIONES:
                continue
            dx, dy = accion_a_dirs(accion)
            if not self.evitar_paredes or accion == ACCION_QUIETO:
                return dx, dy
            dx, dy = self._sin_empujar_pared(dx, dy)
            if (dx, dy) != (0, 0):
                return dx, dy
        # Ninguna acción probable sirve (p. ej. en una esquina): volver hacia el centro.
        return self._hacia_el_centro()

    def _sin_empujar_pared(self, dx: int, dy: int) -> Tuple[int, int]:
        """Quita la parte de la dirección que va contra una pared que el jugador ya toca."""
        if (dx < 0 and self.jugador.left <= 0) or (dx > 0 and self.jugador.right >= self.w):
            dx = 0
        if (dy < 0 and self.jugador.top <= 0) or (dy > 0 and self.jugador.bottom >= self.h):
            dy = 0
        return dx, dy

    def _hacia_el_centro(self) -> Tuple[int, int]:
        dx = self.w // 2 - self.jugador.centerx
        dy = self.h // 2 - self.jugador.centery
        return (dx > 0) - (dx < 0), (dy > 0) - (dy < 0)

    # ---- pantallas de menú ----
    def _pantalla_texto(self, titulo: str, lineas: List[str]) -> None:
        """Pantalla negra con un título y las últimas líneas que quepan."""
        x0 = int(60 * self.escala)
        alto_linea = self.fuente_chica.get_linesize() + 4
        self.pantalla.fill(COLOR_NEGRO)
        self.pantalla.blit(self.fuente.render(titulo, True, COLOR_BLANCO), (x0, int(50 * self.escala)))
        y = int(110 * self.escala)
        visibles = max(3, (self.h - y - 20) // alto_linea)
        for linea in lineas[-visibles:]:
            self.pantalla.blit(self.fuente_chica.render(linea, True, COLOR_BLANCO), (x0, y))
            y += alto_linea
        pygame.display.flip()

    def _dibujar_menu(self, mensaje: str = "") -> None:
        self.pantalla.fill(COLOR_NEGRO)
        titulo = self.fuente.render("Esquivar pelotas", True, COLOR_BLANCO)
        self.pantalla.blit(titulo, (self.w // 2 - titulo.get_width() // 2, int(50 * self.escala)))

        opciones = [
            "M — Manual",
            "A — Automático",
            "1 — MLP",
            "2 — Árbol",
            "V — Modelos guardados",
            "T — Entrenar",
            "C — Guardar",
            "F — Pantalla completa",
            "Q — Salir",
        ]
        x0 = int(60 * self.escala)
        y = int(120 * self.escala)
        alto_linea = self.fuente_chica.get_linesize() + 4
        for opcion in opciones:
            self.pantalla.blit(self.fuente_chica.render(opcion, True, COLOR_BLANCO), (x0, y))
            y += alto_linea

        y += 10
        memoria = f"Memoria: {len(self.datos)} | Sin guardar: {len(self.datos) - self.exportados}"
        self.pantalla.blit(self.fuente_chica.render(memoria, True, COLOR_GRIS), (x0, y))
        if self.supervivencia:
            y += alto_linea
            promedio = sum(self.supervivencia) / len(self.supervivencia) / FPS
            mejor = max(self.supervivencia) / FPS
            texto = (
                f"Supervivencia: {len(self.supervivencia)} partidas, "
                f"promedio {promedio:.1f} s, mejor {mejor:.1f} s"
            )
            self.pantalla.blit(self.fuente_chica.render(texto, True, COLOR_GRIS), (x0, y))
        y += alto_linea
        estado_modelo = "cargado" if self.modelo_entrenado else "pendiente de cargar"
        texto_modelo = (
            f"Modelo seleccionado: {NOMBRES_MODELO[self.modelo_tipo]}, "
            f"versión {self.modelo_nombre_version} | {estado_modelo}"
        )
        self.pantalla.blit(self.fuente_chica.render(texto_modelo, True, COLOR_GRIS), (x0, y))
        if mensaje:
            self.pantalla.blit(
                self.fuente_chica.render(mensaje, True, COLOR_AMARILLO),
                (x0, y + self.fuente_chica.get_linesize() + 8),
            )
        pygame.display.flip()

    def mostrar_menu(self) -> None:
        mensaje = ""
        esperando = True
        while esperando and self.corriendo:
            self._dibujar_menu(mensaje)
            for evento in pygame.event.get():
                if evento.type == pygame.QUIT:
                    self.corriendo = False
                    esperando = False
                elif evento.type == pygame.KEYDOWN:
                    tecla = evento.key
                    if tecla == pygame.K_m:
                        if self.exportados < len(self.datos):
                            self.exportar_csv()  # no perder lo que no se guardó
                        self.modo_auto = False
                        self.datos.clear()
                        self.exportados = 0
                        self.archivos_sesion = []
                        self.cuenta = dict.fromkeys(self.cuenta, 0)
                        self.supervivencia.clear()
                        self.colisiones = 0
                        self._reset()
                        esperando = False
                    elif tecla == pygame.K_a:
                        # Siempre se vuelve a leer del disco, por si entrenaste de nuevo.
                        mensaje = self.cargar_modelo(
                            self.modelo_tipo, self.modelo_ruta, self.modelo_nombre_version
                        )
                        if not self.modelo_entrenado:
                            continue
                        self.modo_auto = True
                        self.supervivencia.clear()
                        self._reset()
                        esperando = False
                    elif tecla == pygame.K_1:
                        mensaje = self.cargar_modelo("mlp")
                    elif tecla == pygame.K_2:
                        mensaje = self.cargar_modelo("arbol")
                    elif tecla == pygame.K_v:
                        mensaje = self.elegir_version()
                    elif tecla == pygame.K_t:
                        mensaje = self.entrenar_modelo()
                    elif tecla == pygame.K_c:
                        mensaje = self.exportar_csv()
                    elif tecla == pygame.K_f:
                        self._cambiar_pantalla_completa()
                    elif tecla == pygame.K_q:
                        self.corriendo = False
                        esperando = False

    def elegir_version(self) -> str:
        """Pantalla para elegir modelo y versión con flechas y Enter."""
        opciones = listar_modelos_guardados(CARPETA_PROYECTO)
        if not opciones:
            return "No hay modelos guardados. Entrena primero."
        seleccion = 0
        for i, (version, tipo, _) in enumerate(opciones):
            if tipo == self.modelo_tipo and version == self.modelo_nombre_version:
                seleccion = i
        alto_linea = self.fuente_chica.get_linesize() + 4
        x0 = int(60 * self.escala)
        y0 = int(150 * self.escala)
        visibles = max(5, (self.h - y0 - 40) // alto_linea)
        while self.corriendo:
            self.pantalla.fill(COLOR_NEGRO)
            titulo = self.fuente.render("Elegir modelo y versión", True, COLOR_BLANCO)
            self.pantalla.blit(titulo, (x0, int(50 * self.escala)))
            ayuda = "Flechas: mover   Enter: cargar   Esc: volver"
            self.pantalla.blit(self.fuente_chica.render(ayuda, True, COLOR_GRIS), (x0, int(95 * self.escala)))
            primera = min(max(0, seleccion - visibles // 2), max(0, len(opciones) - visibles))
            for fila, i in enumerate(range(primera, min(len(opciones), primera + visibles))):
                version, tipo, _ = opciones[i]
                elegida = i == seleccion
                texto = ("> " if elegida else "  ") + f"{version:<28}  {NOMBRES_MODELO[tipo]}"
                color = COLOR_AMARILLO if elegida else COLOR_BLANCO
                self.pantalla.blit(self.fuente_chica.render(texto, True, color), (x0, y0 + fila * alto_linea))
            pygame.display.flip()
            for evento in pygame.event.get():
                if evento.type == pygame.QUIT:
                    self.corriendo = False
                    return ""
                if evento.type != pygame.KEYDOWN:
                    continue
                if evento.key in (pygame.K_ESCAPE, pygame.K_v):
                    return ""
                if evento.key in (pygame.K_UP, pygame.K_w):
                    seleccion = (seleccion - 1) % len(opciones)
                elif evento.key in (pygame.K_DOWN, pygame.K_s):
                    seleccion = (seleccion + 1) % len(opciones)
                elif evento.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                    version, tipo, ruta = opciones[seleccion]
                    if version == "actual":
                        return self.cargar_modelo(tipo)
                    return self.cargar_modelo(tipo, ruta, version)
            pygame.time.wait(15)
        return ""

    # ---- dibujo ----
    def _cambiar_pantalla_completa(self) -> None:
        self._pantalla_completa = not self._pantalla_completa
        if self._pantalla_completa:
            info = pygame.display.Info()
            self.pantalla = pygame.display.set_mode((info.current_w, info.current_h), pygame.FULLSCREEN)
        else:
            self.pantalla = pygame.display.set_mode(self._ventana)
        self.w, self.h = self.pantalla.get_size()
        self.fondo = pygame.transform.smoothscale(self.fondo, (self.w, self.h))
        self._reset()

    def _dibujar(self) -> None:
        self.pantalla.blit(self.fondo, (0, 0))
        # Cruz en el centro de la pantalla
        centro_x, centro_y = self.w // 2, self.h // 2
        pygame.draw.line(self.pantalla, COLOR_BLANCO, (centro_x, centro_y - 10), (centro_x, centro_y + 10), 1)
        pygame.draw.line(self.pantalla, COLOR_BLANCO, (centro_x - 10, centro_y), (centro_x + 10, centro_y), 1)

        self.contador_animacion += 1
        if self.contador_animacion >= FOTOGRAMAS_POR_CUADRO_ANIMACION:
            self.cuadro_animacion = (self.cuadro_animacion + 1) % len(self.cuadros_jugador)
            self.contador_animacion = 0
        self.pantalla.blit(self.cuadros_jugador[self.cuadro_animacion], self.jugador.topleft)

        for i, pelota in enumerate(self.pelotas):
            imagen = self.imagen_pelota if i % 2 == 0 else self.imagen_pelota2
            self.pantalla.blit(imagen, pelota.rect.topleft)

        assert self.perseguidor is not None
        centro_perseguidor = (int(self.perseguidor.x), int(self.perseguidor.y))
        radio = int(self.perseguidor.radio)
        pygame.draw.circle(self.pantalla, COLOR_PERSEGUIDOR, centro_perseguidor, radio)
        pygame.draw.circle(self.pantalla, COLOR_BORDE_PERSEGUIDOR, centro_perseguidor, radio, 3)

        if self.modo_auto:
            modo = f"AUTO {NOMBRES_MODELO[self.modelo_tipo]} [{self.modelo_nombre_version}]"
        else:
            modo = "MANUAL"
        hud = f"[{modo}] {len(self.datos)}  golpes={self.colisiones}  t={self.frames_vivos / FPS:.1f}s"
        self.pantalla.blit(self.fuente_chica.render(hud, True, COLOR_AMARILLO), (10, 8))
        if not self.modo_auto and self.datos:
            # Balance de acciones en vivo, para saber qué te falta practicar.
            total = max(1, self.cuenta["total"])
            quieto = self.cuenta["quieto"] / total
            diagonales = self.cuenta["diag"] / total
            en_pared = self.cuenta["borde"] / total
            linea = f"quieto {quieto:.0%}  diagonales {diagonales:.0%}  en pared {en_pared:.0%}"
            self.pantalla.blit(
                self.fuente_chica.render(linea, True, COLOR_AMARILLO),
                (10, 8 + self.fuente_chica.get_linesize()),
            )

    # ---- bucle principal ----
    def jugar(self) -> None:
        reloj = pygame.time.Clock()
        while self.corriendo:
            for evento in pygame.event.get():
                if evento.type == pygame.QUIT:
                    self.corriendo = False
                    return
                if evento.type == pygame.KEYDOWN:
                    if evento.key in (pygame.K_ESCAPE, pygame.K_p):
                        return
                    if evento.key == pygame.K_q:
                        self.corriendo = False
                        return
                    if evento.key == pygame.K_f:
                        self._cambiar_pantalla_completa()

            if self.modo_auto:
                dx, dy = self.decision_auto()
            else:
                dx, dy = self._dir_teclado(pygame.key.get_pressed())
                self.registrar(dx, dy)

            self._mover_jugador(dx, dy)
            self._mover_pelotas()
            self._mover_perseguidor()
            self.frames_vivos += 1

            if self._colision():
                self.colisiones += 1
                self.supervivencia.append(self.frames_vivos)
                if not self.modo_auto:
                    self.marcar_choque()
                self._reset()

            self._dibujar()
            pygame.display.flip()
            reloj.tick(FPS)

    def loop(self) -> None:
        while self.corriendo:
            self.mostrar_menu()
            if self.corriendo:
                self.jugar()
        pygame.quit()


if __name__ == "__main__":
    Juego().loop()
