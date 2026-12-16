#!/usr/bin/env python3
"""
Cascarón: esquivar con movimiento en 8 direcciones + registro de datos.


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

import pygame

BASE_W, BASE_H = 1280, 800
WINDOW_FRACTION = 0.90
N_PELOTAS = 2
CSV_NAME = "datos_esquivar.csv"

ACCION_QUIETO = 0
ACCION_ARR = 1
ACCION_ABA = 2
ACCION_IZQ = 3
ACCION_DER = 4
ACCION_ARR_IZQ = 5
ACCION_ARR_DER = 6
ACCION_ABA_IZQ = 7
ACCION_ABA_DER = 8

ACCION_NOMBRES = {
    ACCION_QUIETO: "quieto",
    ACCION_ARR: "arriba",
    ACCION_ABA: "abajo",
    ACCION_IZQ: "izq",
    ACCION_DER: "der",
    ACCION_ARR_IZQ: "arr-izq",
    ACCION_ARR_DER: "arr-der",
    ACCION_ABA_IZQ: "aba-izq",
    ACCION_ABA_DER: "aba-der",
}


def dirs_a_accion(dx: int, dy: int) -> int:
    return {
        (0, 0): ACCION_QUIETO,
        (0, -1): ACCION_ARR,
        (0, 1): ACCION_ABA,
        (-1, 0): ACCION_IZQ,
        (1, 0): ACCION_DER,
        (-1, -1): ACCION_ARR_IZQ,
        (1, -1): ACCION_ARR_DER,
        (-1, 1): ACCION_ABA_IZQ,
        (1, 1): ACCION_ABA_DER,
    }.get((dx, dy), ACCION_QUIETO)


def accion_a_dirs(accion: int) -> Tuple[int, int]:
    return {
        ACCION_QUIETO: (0, 0),
        ACCION_ARR: (0, -1),
        ACCION_ABA: (0, 1),
        ACCION_IZQ: (-1, 0),
        ACCION_DER: (1, 0),
        ACCION_ARR_IZQ: (-1, -1),
        ACCION_ARR_DER: (1, -1),
        ACCION_ABA_IZQ: (-1, 1),
        ACCION_ABA_DER: (1, 1),
    }.get(accion, (0, 0))


def tamano_ventana() -> Tuple[int, int]:
    pygame.display.init()
    info = pygame.display.Info()
    sw = info.current_w or BASE_W
    sh = info.current_h or BASE_H
    w = min(max(BASE_W, int(sw * WINDOW_FRACTION)), max(640, sw - 40))
    h = min(max(BASE_H, int(sh * WINDOW_FRACTION)), max(480, sh - 80))
    return w, h


@dataclass
class Sample:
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


FEATURE_NAMES = [
    "ball1_dx",
    "ball1_dy",
    "ball1_vx",
    "ball1_vy",
    "ball2_dx",
    "ball2_dy",
    "ball2_vx",
    "ball2_vy",
    "chase_dx",
    "chase_dy",
    "player_x",
    "player_y",
    "move_dx",
    "move_dy",
    "accion",
    "episodio",
    "frame",
    "ancho",
    "alto",
    "termino_en_choque",
]
MODEL_FEATURE_NAMES = FEATURE_NAMES[:12]
MODEL_FILES = {
    "mlp": "mlp.joblib",
    "arbol": "arbol_decision.joblib",
}
MODEL_LABELS = {
    "mlp": "MLP",
    "arbol": "árbol de decisión",
}
DATOS_DIR = "datos"
VERSIONES_DIR = os.path.join("modelos", "versiones")
ARCHIVO_A_TIPO = {archivo: tipo for tipo, archivo in MODEL_FILES.items()}


def listar_modelos_guardados(base: str) -> List[Tuple[str, str, str]]:
    """Devuelve (versión, tipo, ruta) de cada modelo guardado, del más nuevo al más viejo.

    La versión "actual" es la copia en modelos/ del último entrenamiento.
    """
    lista: List[Tuple[str, str, str]] = []
    for archivo, tipo in ARCHIVO_A_TIPO.items():
        ruta = os.path.join(base, "modelos", archivo)
        if os.path.isfile(ruta):
            lista.append(("actual", tipo, ruta))
    carpeta = os.path.join(base, VERSIONES_DIR)
    if os.path.isdir(carpeta):
        versiones = [
            v for v in os.listdir(carpeta) if os.path.isdir(os.path.join(carpeta, v))
        ]
        versiones.sort(key=lambda v: os.path.getmtime(os.path.join(carpeta, v)), reverse=True)
        for v in versiones:
            for archivo, tipo in ARCHIVO_A_TIPO.items():
                ruta = os.path.join(carpeta, v, archivo)
                if os.path.isfile(ruta):
                    lista.append((v, tipo, ruta))
    return lista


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


class Juego:
    def __init__(self, tamano: Optional[Tuple[int, int]] = None) -> None:
        pygame.init()
        self.w, self.h = tamano or tamano_ventana()
        self._ventana = (self.w, self.h)
        self.pantalla = pygame.display.set_mode(self._ventana)
        pygame.display.set_caption("Esquivar pelotas")
        self._fullscreen = False

        self.BLANCO = (255, 255, 255)
        self.NEGRO = (0, 0, 0)
        self.GRIS = (200, 200, 200)
        self.AMARILLO = (255, 220, 120)

        self.scale = max(1.0, min(self.w / BASE_W, self.h / BASE_H) * 1.15)
        self.speed = max(3, int(6 * self.scale))
        self.player_size = (int(36 * self.scale), int(52 * self.scale))
        self.ball_size = (int(22 * self.scale), int(22 * self.scale))

        self.fuente = pygame.font.SysFont("Arial", int(24 * self.scale))
        self.fuente_chica = pygame.font.SysFont("Arial", int(18 * self.scale))
        self._cargar_assets()

        self.corriendo = True
        self.modo_auto = False
        self.datos: List[Sample] = []
        self.exportados = 0  # filas de self.datos ya guardadas en disco
        self.archivos_sesion: List[str] = []  # CSV guardados desde la última M
        self.cuenta = {"total": 0, "quieto": 0, "diag": 0, "borde": 0}
        self.inicio_episodio = 0  # índice en self.datos donde empieza la partida
        self.supervivencia: List[int] = []  # fotogramas vividos por partida
        self.episodio = 0
        self.colisiones = 0
        self.frames_vivos = 0
        self.frame_i = 0
        self.frame_tick = 0

        self.modelo = None
        self.modelo_entrenado = False
        self.modelo_tipo = "mlp"
        self.modelo_ruta: Optional[str] = None  # None = la versión "actual"
        self.modelo_nombre_version = "actual"

        self.jugador = pygame.Rect(0, 0, *self.player_size)
        self.pelotas: List[Pelota] = []
        self.perseguidor: Optional[Perseguidor] = None
        self._reset()

    def _cargar_assets(self) -> None:
        def load(path: str, size: Tuple[int, int], color=(180, 180, 180)) -> pygame.Surface:
            try:
                img = pygame.image.load(path).convert_alpha()
                return pygame.transform.smoothscale(img, size)
            except Exception:
                s = pygame.Surface(size, pygame.SRCALPHA)
                s.fill((*color, 255))
                return s

        base = os.path.dirname(os.path.abspath(__file__))
        sp = os.path.join(base, "assets", "sprites")
        gm = os.path.join(base, "assets", "game")
        self.frames = [
            load(os.path.join(sp, f"mono_frame_{i}.png"), self.player_size) for i in (1, 2, 3, 4)
        ]
        self.ball_img = load(os.path.join(sp, "purple_ball.png"), self.ball_size, (160, 100, 255))
        self.ball_img2 = self.ball_img.copy()
        self.ball_img2.fill((255, 120, 40, 80), special_flags=pygame.BLEND_RGBA_ADD)
        self.fondo = load(os.path.join(gm, "fondo2.png"), (self.w, self.h), (30, 35, 50))

    def _reset(self) -> None:
        self.episodio += 1
        self.inicio_episodio = len(self.datos)
        self.jugador.center = (self.w // 2, self.h // 2)
        self.frames_vivos = 0
        self.pelotas.clear()
        for i in range(N_PELOTAS):
            side = -1 if i % 2 == 0 else 1
            x = int(self.w * 0.1) if side < 0 else int(self.w * 0.9)
            y = random.randint(40, self.h - 40)
            vx = random.uniform(3.5, 7.5) * self.scale * side
            vy = random.uniform(-5.0, 5.0) * self.scale
            if abs(vy) < 1.5 * self.scale:
                vy = 2.5 * self.scale * (1 if i % 2 == 0 else -1)
            self.pelotas.append(Pelota(pygame.Rect(x, y, *self.ball_size), vx, vy))

        ang = random.uniform(0, math.tau)
        dist = min(self.w, self.h) * 0.35
        self.perseguidor = Perseguidor(
            x=self.w / 2 + math.cos(ang) * dist,
            y=self.h / 2 + math.sin(ang) * dist,
            radio=28 * self.scale,
            velocidad=2.8 * self.scale,
        )

    # ---- movimiento ----
    def _dir_teclado(self, keys) -> Tuple[int, int]:
        dx = dy = 0
        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            dx -= 1
        if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            dx += 1
        if keys[pygame.K_UP] or keys[pygame.K_w]:
            dy -= 1
        if keys[pygame.K_DOWN] or keys[pygame.K_s]:
            dy += 1
        return max(-1, min(1, dx)), max(-1, min(1, dy))

    def _mover_jugador(self, dx: int, dy: int) -> None:
        self.jugador.x += dx * self.speed
        self.jugador.y += dy * self.speed
        self.jugador.clamp_ip(self.pantalla.get_rect())

    def _mover_pelotas(self) -> None:
        for p in self.pelotas:
            p.rect.x += int(p.vx)
            p.rect.y += int(p.vy)
            if p.rect.left <= 0 or p.rect.right >= self.w:
                p.vx *= -1
                p.rect.x = max(0, min(p.rect.x, self.w - p.rect.w))
            if p.rect.top <= 0 or p.rect.bottom >= self.h:
                p.vy *= -1
                p.rect.y = max(0, min(p.rect.y, self.h - p.rect.h))

    def _mover_perseguidor(self) -> None:
        assert self.perseguidor is not None
        dx = self.jugador.centerx - self.perseguidor.x
        dy = self.jugador.centery - self.perseguidor.y
        dist = math.hypot(dx, dy) or 1.0
        self.perseguidor.x += self.perseguidor.velocidad * dx / dist
        self.perseguidor.y += self.perseguidor.velocidad * dy / dist
        r = self.perseguidor.radio
        self.perseguidor.x = max(r, min(self.w - r, self.perseguidor.x))
        self.perseguidor.y = max(r, min(self.h - r, self.perseguidor.y))

    def _colision(self) -> bool:
        assert self.perseguidor is not None
        if self.jugador.colliderect(self.perseguidor.hitbox()):
            return True
        return any(self.jugador.colliderect(p.rect) for p in self.pelotas)

    # ---- datos ----
    def _feat_pelota(self, p: Pelota) -> Tuple[float, float, float, float]:
        return (
            float(p.rect.centerx - self.jugador.centerx),
            float(p.rect.centery - self.jugador.centery),
            float(p.vx),
            float(p.vy),
        )

    def construir_sample(self, move_dx: int, move_dy: int) -> Sample:
        assert self.perseguidor is not None
        f: List[float] = []
        for i in range(2):
            if i < len(self.pelotas):
                f.extend(self._feat_pelota(self.pelotas[i]))
            else:
                f.extend([0.0, 0.0, 0.0, 0.0])
        return Sample(
            ball1_dx=f[0],
            ball1_dy=f[1],
            ball1_vx=f[2],
            ball1_vy=f[3],
            ball2_dx=f[4],
            ball2_dy=f[5],
            ball2_vx=f[6],
            ball2_vy=f[7],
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
        s = self.construir_sample(move_dx, move_dy)
        self.datos.append(s)
        self.cuenta["total"] += 1
        self.cuenta["quieto"] += s.accion == ACCION_QUIETO
        self.cuenta["diag"] += s.accion >= ACCION_ARR_IZQ
        self.cuenta["borde"] += (
            min(s.player_x, self.w - s.player_x) < self.w * 0.08
            or min(s.player_y, self.h - s.player_y) < self.h * 0.08
        )

    def marcar_choque(self) -> None:
        """Marca las muestras de la partida actual como 'terminó en choque'."""
        for s in self.datos[self.inicio_episodio :]:
            s.termino_en_choque = 1

    def exportar_csv(self) -> str:
        """Guarda las filas nuevas en datos/partida_FECHA.csv sin borrar nada."""
        nuevas = self.datos[self.exportados :]
        if not nuevas:
            return "No hay datos nuevos que guardar."
        base = os.path.dirname(os.path.abspath(__file__))
        carpeta = os.path.join(base, DATOS_DIR)
        os.makedirs(carpeta, exist_ok=True)
        sello = time.strftime("partida_%Y%m%d_%H%M%S")
        nombre, n = f"{sello}.csv", 2
        while os.path.exists(os.path.join(carpeta, nombre)):
            nombre, n = f"{sello}_{n}.csv", n + 1
        ruta = os.path.join(carpeta, nombre)
        with open(ruta, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FEATURE_NAMES)
            w.writeheader()
            for s in nuevas:
                w.writerow(asdict(s))
        self.exportados = len(self.datos)
        self.archivos_sesion.append(ruta)
        return f"Guardado {DATOS_DIR}/{nombre} ({len(nuevas)} filas)."

    # ---- modelos entrenados ----
    def entrenar_modelo(self) -> str:
        """Pantalla para reentrenar el MLP y el árbol sin salir del juego."""
        import threading

        base = os.path.dirname(os.path.abspath(__file__))
        x0 = int(60 * self.scale)
        alto_linea = self.fuente_chica.get_linesize() + 4

        def pantalla(lineas: List[str], titulo: str) -> None:
            self.pantalla.fill(self.NEGRO)
            self.pantalla.blit(self.fuente.render(titulo, True, self.BLANCO), (x0, int(50 * self.scale)))
            y = int(110 * self.scale)
            visibles = max(3, (self.h - y - 20) // alto_linea)
            for linea in lineas[-visibles:]:
                self.pantalla.blit(self.fuente_chica.render(linea, True, self.BLANCO), (x0, y))
                y += alto_linea
            pygame.display.flip()

        # 1) ¿Con qué datos?
        sin_guardar = len(self.datos) - self.exportados
        opciones = [
            "1 — Esta sesión",
            "2 — Todos los datos",
            "Esc — Volver",
        ]
        eleccion = None
        while eleccion is None and self.corriendo:
            pantalla(opciones, "Reentrenar MLP y árbol de decisión")
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.corriendo = False
                    return ""
                if e.type == pygame.KEYDOWN:
                    if e.key in (pygame.K_ESCAPE, pygame.K_t):
                        return ""
                    if e.key in (pygame.K_1, pygame.K_KP1):
                        eleccion = "sesion"
                    elif e.key in (pygame.K_2, pygame.K_KP2):
                        eleccion = "todos"
            pygame.time.wait(15)
        if eleccion is None:
            return ""
        if sin_guardar > 0:
            self.exportar_csv()  # lo jugado también cuenta, y queda guardado

        import entrenar_modelos as em

        if eleccion == "sesion":
            csvs = [Path(p) for p in self.archivos_sesion]
            if not csvs:
                return "Esta sesión no tiene datos: presiona M y juega primero."
        else:
            csvs = em.todos_los_csvs(Path(base))

        # 2) Entrenar en otro hilo para que la ventana no se congele.
        registro: List[str] = []
        resultado: dict = {}

        def trabajo() -> None:
            try:
                resultado["ok"] = em.entrenar(
                    csvs,
                    salida=Path(base) / "modelos",
                    validar=False,
                    log=lambda t: registro.extend(t.splitlines() or [""]),
                )
            except Exception as exc:  # se muestra en pantalla
                resultado["error"] = str(exc)

        hilo = threading.Thread(target=trabajo, daemon=True)
        hilo.start()
        puntos = 0
        while hilo.is_alive():
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.corriendo = False
            puntos = (puntos + 1) % 40
            pantalla(registro + ["Entrenando" + "." * (puntos // 10)], "Entrenando...")
            pygame.time.wait(50)
        if "error" in resultado:
            return f"No se pudo entrenar: {resultado['error']}"
        version = resultado["ok"]["version_nombre"]
        msg = self.cargar_modelo(self.modelo_tipo)
        return f"Entrenado (versión {version}). {msg}"

    def cargar_modelo(
        self, tipo: str, ruta: Optional[str] = None, version: str = "actual"
    ) -> str:
        """Carga un modelo. Sin ``ruta`` carga la versión actual (modelos/*.joblib)."""
        if tipo not in MODEL_FILES:
            return "Modelo no reconocido."

        self.modelo = None
        self.modelo_entrenado = False
        self.modelo_tipo = tipo
        self.modelo_ruta = ruta
        self.modelo_nombre_version = version if ruta else "actual"
        base = os.path.dirname(os.path.abspath(__file__))
        if ruta is None:
            ruta = os.path.join(base, "modelos", MODEL_FILES[tipo])
        if not os.path.isfile(ruta):
            return f"No se encontró {os.path.relpath(ruta, base)}. Entrena primero."

        try:
            import joblib

            paquete = joblib.load(ruta)
            if not isinstance(paquete, dict) or "modelo" not in paquete:
                return "Archivo de modelo inválido; vuelve a entrenarlo."
            self.modelo_version = int(paquete.get("version", 1))
            if self.modelo_version >= 2:
                from caracteristicas import NOMBRES_CARACTERISTICAS

                esperadas = NOMBRES_CARACTERISTICAS
            else:
                esperadas = MODEL_FEATURE_NAMES
            if paquete.get("caracteristicas") != esperadas:
                return "Las características no coinciden; vuelve a entrenar."
            if paquete.get("acciones") != ACCION_NOMBRES:
                return "Las etiquetas de acciones no coinciden; vuelve a entrenar."
            modelo = paquete["modelo"]
            if not hasattr(modelo, "predict"):
                return "El archivo no contiene un clasificador válido."
        except Exception as exc:
            return f"No se pudo cargar el modelo: {exc}"

        self.modelo = modelo
        self.modelo_entrenado = True
        return f"Cargado: {MODEL_LABELS[tipo]} (versión {self.modelo_nombre_version})"

    def decision_auto(self) -> Tuple[int, int]:
        if not self.modelo_entrenado or self.modelo is None:
            return 0, 0
        muestra = self.construir_sample(0, 0)
        if getattr(self, "modelo_version", 1) >= 2:
            from caracteristicas import calcular_caracteristicas

            entrada = calcular_caracteristicas(asdict(muestra), self.w, self.h)
        else:
            entrada = [[getattr(muestra, nombre) for nombre in MODEL_FEATURE_NAMES]]
        accion = int(self.modelo.predict(entrada)[0])
        if accion not in ACCION_NOMBRES:
            return 0, 0
        return accion_a_dirs(accion)

    # ---- menú ----
    def _dibujar_menu(self, msg: str = "") -> None:
        self.pantalla.fill(self.NEGRO)
        titulo = self.fuente.render("Esquivar pelotas", True, self.BLANCO)
        self.pantalla.blit(titulo, (self.w // 2 - titulo.get_width() // 2, int(50 * self.scale)))

        lineas = [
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
        x0 = int(60 * self.scale)
        y = int(120 * self.scale)
        for op in lineas:
            self.pantalla.blit(self.fuente_chica.render(op, True, self.BLANCO), (x0, y))
            y += self.fuente_chica.get_linesize() + 4

        y += 10
        self.pantalla.blit(
            self.fuente_chica.render(
                f"Memoria: {len(self.datos)} | Sin guardar: {len(self.datos) - self.exportados}",
                True,
                self.GRIS,
            ),
            (x0, y),
        )
        if self.supervivencia:
            y += self.fuente_chica.get_linesize() + 4
            prom = sum(self.supervivencia) / len(self.supervivencia) / 45
            texto = (
                f"Supervivencia: {len(self.supervivencia)} partidas, "
                f"promedio {prom:.1f} s, mejor {max(self.supervivencia) / 45:.1f} s"
            )
            self.pantalla.blit(self.fuente_chica.render(texto, True, self.GRIS), (x0, y))
        y += self.fuente_chica.get_linesize() + 4
        estado_modelo = "cargado" if self.modelo_entrenado else "pendiente de cargar"
        texto_modelo = (
            f"Modelo seleccionado: {MODEL_LABELS[self.modelo_tipo]}, "
            f"versión {self.modelo_nombre_version} | {estado_modelo}"
        )
        self.pantalla.blit(
            self.fuente_chica.render(texto_modelo, True, self.GRIS),
            (x0, y),
        )
        if msg:
            self.pantalla.blit(
                self.fuente_chica.render(msg, True, self.AMARILLO),
                (x0, y + self.fuente_chica.get_linesize() + 8),
            )
        pygame.display.flip()

    def mostrar_menu(self) -> None:
        msg = ""
        esperando = True
        while esperando and self.corriendo:
            self._dibujar_menu(msg)
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.corriendo = False
                    esperando = False
                elif e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_m:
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
                    elif e.key == pygame.K_a:
                        # Siempre se vuelve a leer del disco, por si entrenaste
                        # de nuevo mientras el juego estaba abierto.
                        msg = self.cargar_modelo(
                            self.modelo_tipo, self.modelo_ruta, self.modelo_nombre_version
                        )
                        if not self.modelo_entrenado:
                            continue
                        self.modo_auto = True
                        self.supervivencia.clear()
                        self._reset()
                        esperando = False
                    elif e.key == pygame.K_1:
                        msg = self.cargar_modelo("mlp")
                    elif e.key == pygame.K_2:
                        msg = self.cargar_modelo("arbol")
                    elif e.key == pygame.K_v:
                        msg = self.elegir_version()
                    elif e.key == pygame.K_t:
                        msg = self.entrenar_modelo()
                    elif e.key == pygame.K_c:
                        msg = self.exportar_csv()
                    elif e.key == pygame.K_f:
                        self._toggle_fs()
                    elif e.key == pygame.K_q:
                        self.corriendo = False
                        esperando = False

    def elegir_version(self) -> str:
        """Pantalla para elegir modelo y versión con flechas y Enter."""
        base = os.path.dirname(os.path.abspath(__file__))
        opciones = listar_modelos_guardados(base)
        if not opciones:
            return "No hay modelos guardados. Entrena primero."
        sel = 0
        for i, (v, t, r) in enumerate(opciones):
            if t == self.modelo_tipo and v == self.modelo_nombre_version:
                sel = i
        alto_linea = self.fuente_chica.get_linesize() + 4
        x0 = int(60 * self.scale)
        y0 = int(150 * self.scale)
        visibles = max(5, (self.h - y0 - 40) // alto_linea)
        while self.corriendo:
            self.pantalla.fill(self.NEGRO)
            titulo = self.fuente.render("Elegir modelo y versión", True, self.BLANCO)
            self.pantalla.blit(titulo, (x0, int(50 * self.scale)))
            ayuda = "Flechas: mover   Enter: cargar   Esc: volver"
            self.pantalla.blit(self.fuente_chica.render(ayuda, True, self.GRIS), (x0, int(95 * self.scale)))
            inicio = min(max(0, sel - visibles // 2), max(0, len(opciones) - visibles))
            for fila, i in enumerate(range(inicio, min(len(opciones), inicio + visibles))):
                version, tipo, _ = opciones[i]
                texto = f"{version:<28}  {MODEL_LABELS[tipo]}"
                color = self.AMARILLO if i == sel else self.BLANCO
                marca = "> " if i == sel else "  "
                self.pantalla.blit(
                    self.fuente_chica.render(marca + texto, True, color),
                    (x0, y0 + fila * alto_linea),
                )
            pygame.display.flip()
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.corriendo = False
                    return ""
                if e.type != pygame.KEYDOWN:
                    continue
                if e.key in (pygame.K_ESCAPE, pygame.K_v):
                    return ""
                if e.key in (pygame.K_UP, pygame.K_w):
                    sel = (sel - 1) % len(opciones)
                elif e.key in (pygame.K_DOWN, pygame.K_s):
                    sel = (sel + 1) % len(opciones)
                elif e.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                    version, tipo, ruta = opciones[sel]
                    if version == "actual":
                        return self.cargar_modelo(tipo)
                    return self.cargar_modelo(tipo, ruta, version)
            pygame.time.wait(15)
        return ""

    def _toggle_fs(self) -> None:
        self._fullscreen = not self._fullscreen
        if self._fullscreen:
            info = pygame.display.Info()
            self.pantalla = pygame.display.set_mode(
                (info.current_w, info.current_h), pygame.FULLSCREEN
            )
        else:
            self.pantalla = pygame.display.set_mode(self._ventana)
        self.w, self.h = self.pantalla.get_size()
        self.fondo = pygame.transform.smoothscale(self.fondo, (self.w, self.h))
        self._reset()

    def _dibujar(self) -> None:
        self.pantalla.blit(self.fondo, (0, 0))
        pygame.draw.line(
            self.pantalla, (255, 255, 255), (self.w // 2, self.h // 2 - 10), (self.w // 2, self.h // 2 + 10), 1
        )
        pygame.draw.line(
            self.pantalla, (255, 255, 255), (self.w // 2 - 10, self.h // 2), (self.w // 2 + 10, self.h // 2), 1
        )

        self.frame_tick += 1
        if self.frame_tick >= 8:
            self.frame_i = (self.frame_i + 1) % len(self.frames)
            self.frame_tick = 0
        self.pantalla.blit(self.frames[self.frame_i], self.jugador.topleft)

        for i, p in enumerate(self.pelotas):
            self.pantalla.blit(self.ball_img if i % 2 == 0 else self.ball_img2, p.rect.topleft)

        assert self.perseguidor is not None
        pygame.draw.circle(
            self.pantalla,
            (220, 60, 60),
            (int(self.perseguidor.x), int(self.perseguidor.y)),
            int(self.perseguidor.radio),
        )
        pygame.draw.circle(
            self.pantalla,
            (255, 200, 200),
            (int(self.perseguidor.x), int(self.perseguidor.y)),
            int(self.perseguidor.radio),
            3,
        )

        modo = (
            f"AUTO {MODEL_LABELS[self.modelo_tipo]} [{self.modelo_nombre_version}]"
            if self.modo_auto
            else "MANUAL"
        )
        hud = f"[{modo}] {len(self.datos)}  golpes={self.colisiones}  t={self.frames_vivos / 45:.1f}s"
        self.pantalla.blit(self.fuente_chica.render(hud, True, self.AMARILLO), (10, 8))
        if not self.modo_auto and self.datos:
            # Balance de acciones en vivo, para saber qué te falta practicar.
            n = max(1, self.cuenta["total"])
            quieto = self.cuenta["quieto"] / n
            diag = self.cuenta["diag"] / n
            borde = self.cuenta["borde"] / n
            linea = f"quieto {quieto:.0%}  diagonales {diag:.0%}  en pared {borde:.0%}"
            self.pantalla.blit(
                self.fuente_chica.render(linea, True, self.AMARILLO),
                (10, 8 + self.fuente_chica.get_linesize()),
            )

    def jugar(self) -> None:
        reloj = pygame.time.Clock()
        while self.corriendo:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.corriendo = False
                    return
                if e.type == pygame.KEYDOWN:
                    if e.key in (pygame.K_ESCAPE, pygame.K_p):
                        return
                    if e.key == pygame.K_q:
                        self.corriendo = False
                        return
                    if e.key == pygame.K_f:
                        self._toggle_fs()

            keys = pygame.key.get_pressed()
            if self.modo_auto:
                dx, dy = self.decision_auto()
            else:
                dx, dy = self._dir_teclado(keys)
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
            reloj.tick(45)

    def loop(self) -> None:
        while self.corriendo:
            self.mostrar_menu()
            if self.corriendo:
                self.jugar()
        pygame.quit()


if __name__ == "__main__":
    Juego().loop()
