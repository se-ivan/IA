"""Reconocimiento facial en tiempo real desde la cámara web (o video de prueba).

Diseñado para reconocer rostros tanto de cerca como a distancia (ej. un video en
celular o monitor frente a la cámara) sin parpadeo ni falsos positivos por frames:
  - Detección Haar a mayor resolución (960 px) y rostro mínimo reducido (34 px).
  - Triple compuerta: clase 'desconocido' + confianza/margen Softmax + similitud
    coseno con centroides de embeddings propios de la CNN (GAP y Dense).
  - Histéresis temporal (anti-parpadeo): exige varias detecciones consistentes para
    confirmar una persona, pero retiene el resultado 1.8 s ante parpadeos/giros y
    limpia suavemente en ~0.75 s si entra una persona desconocida.

Controles en vivo en la ventana:
  [1]     Perfil Normal (balanceado)
  [2]     Perfil Estricto (mínimos falsos positivos)
  [3]     Perfil Lejos / Pantalla (máximo alcance para videos en celular)
  [+] [-] Subir / bajar umbral de confianza en vivo
  [H]     Cambiar tiempo de retención anti-parpadeo (1.0s / 1.8s / 2.5s / 3.5s)
  [E]     Activar / desactivar verificación de ojos en Haar
  [U]     Mostrar / ocultar recuadro gris en rostros desconocidos
  [Q/ESC] Salir
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from extract_faces import has_valid_eyes, load_eye_detector, load_haar_detector, square_crop

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class DetectionProfile:
    name: str
    enter_confidence: float
    min_margin: float
    min_gap_sim: float
    min_dense_sim: float
    min_face_size: int
    min_neighbors: int
    confirm_votes: int
    hold_seconds: float


PROFILES: dict[str, DetectionProfile] = {
    "normal": DetectionProfile(
        name="Normal",
        enter_confidence=0.72,
        min_margin=0.22,
        min_gap_sim=0.78,
        min_dense_sim=0.74,
        min_face_size=34,
        min_neighbors=5,
        confirm_votes=6,
        hold_seconds=1.8,
    ),
    "estricto": DetectionProfile(
        name="Estricto",
        enter_confidence=0.82,
        min_margin=0.30,
        min_gap_sim=0.82,
        min_dense_sim=0.78,
        min_face_size=40,
        min_neighbors=6,
        confirm_votes=8,
        hold_seconds=1.5,
    ),
    "lejos": DetectionProfile(
        name="Lejos/Pantalla",
        enter_confidence=0.62,
        min_margin=0.16,
        min_gap_sim=0.72,
        min_dense_sim=0.68,
        min_face_size=28,
        min_neighbors=4,
        confirm_votes=5,
        hold_seconds=2.2,
    ),
}


class HysteresisTracker:
    """Rastreador temporal con histéresis para evitar parpadeo y falsos positivos aislados."""

    def __init__(
        self,
        confirm_window_sec: float = 0.90,
        confirm_votes: int = 6,
        hold_seconds: float = 1.8,
        unknown_clear_seconds: float = 0.75,
        box_hold_seconds: float = 0.30,
    ) -> None:
        self.confirm_window_sec = confirm_window_sec
        self.confirm_votes = confirm_votes
        self.hold_seconds = hold_seconds
        self.unknown_clear_seconds = unknown_clear_seconds
        self.box_hold_seconds = box_hold_seconds

        # Historial reciente: (timestamp, enter_name_or_None, hold_name_or_None, conf, saw_unknown_face)
        self._events: deque[tuple[float, str | None, str | None, float, bool]] = deque()
        self.active_person: str | None = None
        self.active_conf: float = 0.0
        self._last_confirmed_t: float = -1e9
        self._unknown_since_t: float | None = None

        # Suavizado de caja delimitadora para que no parpadee
        self._smooth_box: np.ndarray | None = None
        self._last_box_t: float = -1e9

    def reset_for_profile(self, confirm_votes: int, hold_seconds: float) -> None:
        self.confirm_votes = confirm_votes
        self.hold_seconds = hold_seconds

    def update(
        self,
        now_sec: float,
        enter_person: str | None,
        hold_person: str | None,
        conf: float,
        saw_unknown_face: bool,
        box: tuple[int, int, int, int] | None,
    ) -> tuple[str | None, float, tuple[int, int, int, int] | None]:
        self._events.append((now_sec, enter_person, hold_person, conf, saw_unknown_face))
        cutoff = now_sec - self.confirm_window_sec
        while self._events and self._events[0][0] < cutoff:
            self._events.popleft()

        # Suavizar caja del rostro reconocido
        if box is not None:
            box_arr = np.asarray(box, dtype=np.float32)
            if self._smooth_box is None or (now_sec - self._last_box_t) > self.box_hold_seconds:
                self._smooth_box = box_arr
            else:
                self._smooth_box = 0.45 * box_arr + 0.55 * self._smooth_box
            self._last_box_t = now_sec

        # 1) Si ya hay una persona activa y el frame actual sigue apoyándola (umbral suave de retención)
        if self.active_person is not None and hold_person == self.active_person:
            self._last_confirmed_t = now_sec
            self._unknown_since_t = None
            self.active_conf = 0.35 * conf + 0.65 * self.active_conf

        # 2) Revisar si algún candidato cumple suficientes votos sólidos en la ventana para entrar/cambiar
        enter_votes = [(p, c) for _, p, _, c, _ in self._events if p is not None]
        if enter_votes:
            winner, count = Counter(p for p, _ in enter_votes).most_common(1)[0]
            # Proporción sobre detecciones recientes con rostro (evita falsos positivos en ráfagas mixtas)
            face_events = sum(1 for _, p, h, _, u in self._events if p is not None or h is not None or u)
            ratio = count / max(1, face_events)
            if count >= self.confirm_votes and ratio >= 0.50:
                winner_confs = [c for p, c in enter_votes if p == winner]
                self.active_person = winner
                self.active_conf = float(np.mean(winner_confs))
                self._last_confirmed_t = now_sec
                self._unknown_since_t = None

        # 3) Lógica de liberación (volver a "Nadie reconocido") sin parpadeo
        if self.active_person is not None:
            if saw_unknown_face and hold_person != self.active_person:
                if self._unknown_since_t is None:
                    self._unknown_since_t = now_sec
                elif (now_sec - self._unknown_since_t) >= self.unknown_clear_seconds:
                    self.active_person = None
                    self.active_conf = 0.0
                    self._smooth_box = None
                    self._events.clear()
                    self._unknown_since_t = None
            else:
                self._unknown_since_t = None

            if self.active_person is not None and (now_sec - self._last_confirmed_t) >= self.hold_seconds:
                self.active_person = None
                self.active_conf = 0.0
                self._smooth_box = None
                self._events.clear()

        display_box: tuple[int, int, int, int] | None = None
        if (
            self.active_person is not None
            and self._smooth_box is not None
            and (now_sec - self._last_box_t) <= self.box_hold_seconds
        ):
            display_box = tuple(int(v) for v in self._smooth_box)

        return self.active_person, self.active_conf, display_box


def detect_faces_multiscale(
    frame: np.ndarray,
    detector: cv2.CascadeClassifier,
    eye_detector: cv2.CascadeClassifier | None,
    min_face_size: int,
    min_neighbors: int,
    max_width: int = 960,
) -> list[tuple[int, int, int, int]]:
    h, w = frame.shape[:2]
    scale = min(1.0, max_width / float(w))
    small = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1.0 else frame
    gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    scaled_min = max(24, int(min_face_size * scale))

    raw_faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.08,
        minNeighbors=min_neighbors,
        minSize=(scaled_min, scaled_min),
    )
    boxes: list[tuple[int, int, int, int]] = []
    for x, y, fw, fh in raw_faces:
        # El filtro de ojos solo ayuda en rostros grandes; en caras lejanas (<85px) genera falsos negativos
        if eye_detector is not None and fw >= 85 and not has_valid_eyes(gray, (x, y, fw, fh), eye_detector):
            continue
        inv = 1.0 / scale
        boxes.append((int(x * inv), int(y * inv), int(fw * inv), int(fh * inv)))
    return boxes


def classify_faces(
    frame: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    infer_model: tf.keras.Model,
    class_names: list[str],
    display_names: dict[str, str],
    reject_classes: set[str],
    gap_centroids: dict[str, np.ndarray],
    dense_centroids: dict[str, np.ndarray],
    input_size: tuple[int, int],
    enter_confidence: float,
    hold_confidence: float,
    min_margin: float,
    min_gap_sim: float,
    min_dense_sim: float,
) -> list[dict[str, object]]:
    crops: list[np.ndarray] = []
    valid_boxes: list[tuple[int, int, int, int]] = []
    for box in boxes:
        crop = square_crop(frame, box, output_size=input_size)
        if crop is None:
            continue
        crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32))
        valid_boxes.append(box)

    if not crops:
        return []

    # TTA: se evalúa cada rostro y su espejo y se promedian salidas (menos parpadeo de etiquetas)
    batch = np.stack(crops, axis=0)
    n = len(crops)
    outs = infer_model.predict(np.concatenate([batch, batch[:, :, ::-1]], axis=0), verbose=0)
    gap_batch, dense_batch, probs_batch = [(o[:n] + o[n:]) / 2.0 for o in outs]
    gap_batch = gap_batch / (np.linalg.norm(gap_batch, axis=1, keepdims=True) + 1e-8)
    dense_batch = dense_batch / (np.linalg.norm(dense_batch, axis=1, keepdims=True) + 1e-8)

    results: list[dict[str, object]] = []
    for box, g_vec, d_vec, probs in zip(valid_boxes, gap_batch, dense_batch, probs_batch):
        order = np.argsort(probs)[::-1]
        top1_idx = int(order[0])
        top2_idx = int(order[1]) if len(order) > 1 else top1_idx
        top1_prob = float(probs[top1_idx])
        top2_prob = float(probs[top2_idx]) if top2_idx != top1_idx else 0.0
        margin = top1_prob - top2_prob
        raw_cls = class_names[top1_idx]

        gap_sim = float(np.dot(g_vec, gap_centroids[raw_cls])) if raw_cls in gap_centroids else 0.0
        dense_sim = float(np.dot(d_vec, dense_centroids[raw_cls])) if raw_cls in dense_centroids else 0.0

        is_known_cls = raw_cls not in reject_classes
        enter_ok = (
            is_known_cls
            and top1_prob >= enter_confidence
            and margin >= min_margin
            and (not gap_centroids or gap_sim >= min_gap_sim)
            and (not dense_centroids or dense_sim >= min_dense_sim)
        )
        hold_ok = (
            is_known_cls
            and top1_prob >= hold_confidence
            and margin >= max(0.10, min_margin - 0.08)
            and (not gap_centroids or gap_sim >= (min_gap_sim - 0.05))
            and (not dense_centroids or dense_sim >= (min_dense_sim - 0.05))
        )
        results.append({
            "box": box,
            "enter_ok": enter_ok,
            "hold_ok": hold_ok,
            "raw_class": raw_cls,
            "name": display_names[raw_cls] if is_known_cls else None,
            "confidence": top1_prob,
            "margin": margin,
            "gap_sim": gap_sim,
            "dense_sim": dense_sim,
        })
    return results


def draw_hud(
    frame: np.ndarray,
    detections: list[dict[str, object]],
    stable_person: str | None,
    stable_conf: float,
    stable_box: tuple[int, int, int, int] | None,
    fps: float,
    profile_name: str,
    enter_confidence: float,
    hold_seconds: float,
    eye_check_on: bool,
    show_unknown_box: bool,
) -> np.ndarray:
    h, w = frame.shape[:2]

    # Mostrar recuadro gris sutil en rostros no reconocidos si está activado
    if show_unknown_box:
        for det in detections:
            if not det["enter_ok"] and not (stable_person and det["hold_ok"] and det["name"] == stable_person):
                x, y, bw, bh = det["box"]
                cv2.rectangle(frame, (x, y), (x + bw, y + bh), (145, 145, 145), 1)

    # Mostrar recuadro verde suavizado para la persona confirmada
    if stable_person is not None and stable_box is not None:
        x, y, bw, bh = stable_box
        color = (40, 210, 70)
        label = f"{stable_person} ({stable_conf * 100:.0f}%)"
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)
        font_s = max(0.45, min(0.62, w / 900.0))
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_s, 2)
        ty = max(th + 8, y - 6)
        tx = min(x, max(4, w - tw - 12))
        cv2.rectangle(frame, (tx, ty - th - 6), (tx + tw + 8, ty + 4), color, -1)
        cv2.putText(frame, label, (tx + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, font_s, (10, 10, 10), 2)

    overlay = frame.copy()
    bar_h = 52
    if stable_person is not None:
        bar_color = (24, 130, 48)
        banner_text = f"{stable_person} ({stable_conf * 100:.0f}%)"
    else:
        bar_color = (38, 38, 44)
        banner_text = "Nadie reconocido"

    cv2.rectangle(overlay, (0, 0), (w, bar_h), bar_color, -1)
    cv2.rectangle(overlay, (0, h - 30), (w, h), (22, 22, 26), -1)
    cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)

    banner_scale = min(0.85, max(0.48, (w - 32) / max(1, len(banner_text) * 20.0)))
    cv2.putText(frame, banner_text, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, banner_scale, (255, 255, 255), 2, cv2.LINE_AA)

    status = (
        f"FPS:{fps:.0f} | [{profile_name}] 1/2/3 | Umbral:{int(enter_confidence * 100)}% +/- | "
        f"Ret:{hold_seconds:.1f}s [H] | Ojos:{'ON' if eye_check_on else 'OFF'} [E] | [Q]"
    )
    status_scale = min(0.45, max(0.30, (w - 20) / max(1, len(status) * 10.2)))
    cv2.putText(frame, status, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, status_scale, (215, 215, 215), 1, cv2.LINE_AA)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Índice de cámara web (por defecto 0)")
    parser.add_argument("--video", type=Path, default=None, help="Video local opcional en lugar de la cámara")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "face_classifier.keras")
    parser.add_argument("--labels", type=Path, default=ROOT / "models" / "class_names.json")
    parser.add_argument("--perfil", choices=list(PROFILES.keys()), default="normal", help="Perfil inicial: normal, estricto o lejos")
    parser.add_argument("--min-confidence", type=float, default=None, help="Sobrescribe umbral de confianza inicial")
    parser.add_argument("--hold-seconds", type=float, default=None, help="Segundos de retención anti-parpadeo")
    parser.add_argument("--min-face-size", type=int, default=None, help="Tamaño mínimo de rostro en píxeles")
    parser.add_argument("--eye-check", action="store_true", help="Activa verificación estricta de ojos en caras grandes")
    parser.add_argument("--hide-unknown-box", action="store_true", help="No dibuja recuadro gris en rostros desconocidos")
    parser.add_argument("--mirror", action="store_true", help="Voltea la cámara horizontalmente tipo espejo")
    parser.add_argument("--headless-test", action="store_true", help="Ejecuta sin ventana GUI (para pruebas automatizadas)")
    parser.add_argument("--max-frames", type=int, default=0, help="Límite opcional de fotogramas en modo --video")
    parser.add_argument("--save-preview", type=Path, default=None, help="Guarda captura anotada en modo prueba")
    args = parser.parse_args()

    if not args.model.is_file() or not args.labels.is_file():
        parser.error("No se encontró el modelo entrenado. Ejecuta primero src/train_cnn.py")

    base_model = tf.keras.models.load_model(args.model, compile=False)
    infer_model = tf.keras.Model(
        inputs=base_model.input,
        outputs=[
            base_model.get_layer("global_avg_pool").output,
            base_model.get_layer("dense_lrelu").output,
            base_model.output,
        ],
    )
    config = json.loads(args.labels.read_text(encoding="utf-8"))
    class_names: list[str] = config["classes"]
    display_names: dict[str, str] = config["display_names"]
    reject_classes = set(config.get("reject_classes", ["desconocido"]))
    gap_centroids = {k: np.asarray(v, dtype=np.float32) for k, v in config.get("gap_centroids", {}).items()}
    dense_centroids = {k: np.asarray(v, dtype=np.float32) for k, v in config.get("dense_centroids", {}).items()}
    height, width = config.get("input_size", [96, 96])
    input_size = (int(width), int(height))

    profile = DetectionProfile(**PROFILES[args.perfil].__dict__)
    if args.min_confidence is not None:
        profile.enter_confidence = args.min_confidence
    if args.hold_seconds is not None:
        profile.hold_seconds = args.hold_seconds
    if args.min_face_size is not None:
        profile.min_face_size = args.min_face_size

    detector = load_haar_detector("haarcascade_frontalface_alt2.xml")
    eye_detector = load_eye_detector()
    eye_check_on = args.eye_check
    show_unknown_box = not args.hide_unknown_box
    hold_options = [1.0, 1.8, 2.5, 3.5]

    tracker = HysteresisTracker(
        confirm_window_sec=0.90,
        confirm_votes=profile.confirm_votes,
        hold_seconds=profile.hold_seconds,
        unknown_clear_seconds=0.75,
        box_hold_seconds=0.30,
    )

    source = str(args.video) if args.video is not None else args.camera
    if args.video is None and platform.system() == "Darwin":
        capture = cv2.VideoCapture(source, cv2.CAP_AVFOUNDATION)
        if not capture.isOpened():
            capture = cv2.VideoCapture(source)
    else:
        capture = cv2.VideoCapture(source)

    if not capture.isOpened():
        hint = (
            " Verifica permisos de Cámara en Ajustes del Sistema > Privacidad y Seguridad > Cámara."
            if args.video is None
            else ""
        )
        raise RuntimeError(f"No se pudo abrir la fuente de video ({source}).{hint}")

    video_fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
    if args.video is None:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        print(
            "Cámara iniciada. Perfiles: [1] Normal | [2] Estricto | [3] Lejos/Pantalla | "
            "[+/-] Umbral | [H] Retención | [E] Ojos | [Q/ESC] Salir"
        )

    prev_t = time.monotonic()
    fps_smooth = 0.0
    frame_count = 0
    stable_counts: Counter[str] = Counter()
    last_printed: str | None = "__INIT__"
    saved_preview: np.ndarray | None = None

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if args.mirror and args.video is None:
                frame = cv2.flip(frame, 1)

            now_sec = (frame_count / video_fps) if args.video is not None else time.monotonic()

            boxes = detect_faces_multiscale(
                frame,
                detector,
                eye_detector if eye_check_on else None,
                min_face_size=profile.min_face_size,
                min_neighbors=profile.min_neighbors,
                max_width=960,
            )
            hold_conf = max(0.48, profile.enter_confidence - 0.14)
            detections = classify_faces(
                frame,
                boxes,
                infer_model,
                class_names,
                display_names,
                reject_classes,
                gap_centroids,
                dense_centroids,
                input_size,
                enter_confidence=profile.enter_confidence,
                hold_confidence=hold_conf,
                min_margin=profile.min_margin,
                min_gap_sim=profile.min_gap_sim,
                min_dense_sim=profile.min_dense_sim,
            )

            enter_dets = [d for d in detections if d["enter_ok"]]
            hold_dets = [d for d in detections if d["hold_ok"]]
            if enter_dets:
                best = max(enter_dets, key=lambda d: d["box"][2] * d["box"][3])
                enter_person = str(best["name"])
                hold_person = enter_person
                frame_conf = float(best["confidence"])
                best_box = best["box"]
                saw_unknown = False
            elif hold_dets:
                best = max(hold_dets, key=lambda d: d["box"][2] * d["box"][3])
                enter_person = None
                hold_person = str(best["name"])
                frame_conf = float(best["confidence"])
                best_box = best["box"]
                saw_unknown = False
            else:
                enter_person = None
                hold_person = None
                frame_conf = 0.0
                best_box = None
                saw_unknown = len(detections) > 0

            stable_person, stable_conf, stable_box = tracker.update(
                now_sec, enter_person, hold_person, frame_conf, saw_unknown, best_box
            )
            stable_counts[stable_person or "Nadie reconocido"] += 1

            if stable_person != last_printed:
                if stable_person is not None:
                    print(f"[RECONOCIDO] {stable_person} ({stable_conf * 100:.0f}%)")
                else:
                    print("[SIN COINCIDENCIA] Nadie reconocido")
                last_printed = stable_person

            now_wall = time.monotonic()
            inst_fps = 1.0 / max(1e-4, now_wall - prev_t)
            prev_t = now_wall
            fps_smooth = inst_fps if fps_smooth == 0.0 else (0.85 * fps_smooth + 0.15 * inst_fps)

            annotated = draw_hud(
                frame,
                detections,
                stable_person,
                stable_conf,
                stable_box,
                fps_smooth,
                profile.name,
                profile.enter_confidence,
                profile.hold_seconds,
                eye_check_on,
                show_unknown_box,
            )
            if args.save_preview is not None:
                if stable_person is not None and stable_box is not None:
                    saved_preview = annotated.copy()
                elif saved_preview is None and boxes:
                    saved_preview = annotated.copy()

            frame_count += 1
            if not args.headless_test:
                cv2.imshow("FaceCNN — Reconocimiento en tiempo real", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                elif key == ord("1"):
                    profile = DetectionProfile(**PROFILES["normal"].__dict__)
                    tracker.reset_for_profile(profile.confirm_votes, profile.hold_seconds)
                    print(f"Perfil: {profile.name}")
                elif key == ord("2"):
                    profile = DetectionProfile(**PROFILES["estricto"].__dict__)
                    tracker.reset_for_profile(profile.confirm_votes, profile.hold_seconds)
                    print(f"Perfil: {profile.name}")
                elif key == ord("3"):
                    profile = DetectionProfile(**PROFILES["lejos"].__dict__)
                    tracker.reset_for_profile(profile.confirm_votes, profile.hold_seconds)
                    print(f"Perfil: {profile.name}")
                elif key in (ord("h"), ord("H")):
                    idx = min(range(len(hold_options)), key=lambda i: abs(hold_options[i] - profile.hold_seconds))
                    profile.hold_seconds = hold_options[(idx + 1) % len(hold_options)]
                    tracker.hold_seconds = profile.hold_seconds
                    print(f"Retención anti-parpadeo: {profile.hold_seconds:.1f}s")
                elif key in (ord("e"), ord("E")):
                    eye_check_on = not eye_check_on
                    print(f"Filtro de ojos (caras grandes): {'ON' if eye_check_on else 'OFF'}")
                elif key in (ord("u"), ord("U")):
                    show_unknown_box = not show_unknown_box
                elif key in (ord("+"), ord("=")):
                    profile.enter_confidence = min(0.95, round(profile.enter_confidence + 0.05, 2))
                elif key in (ord("-"), ord("_")):
                    profile.enter_confidence = max(0.50, round(profile.enter_confidence - 0.05, 2))

            if args.max_frames and frame_count >= args.max_frames:
                break
    finally:
        capture.release()
        if not args.headless_test:
            cv2.destroyAllWindows()

    if args.save_preview is not None and saved_preview is not None:
        args.save_preview.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.save_preview), saved_preview)

    if args.headless_test:
        print(f"Resumen ({frame_count} frames): {dict(stable_counts)}")


if __name__ == "__main__":
    main()
