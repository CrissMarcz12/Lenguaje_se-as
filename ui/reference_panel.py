from __future__ import annotations

import os
import cv2
import numpy as np

from data.gestures import FINGER_NAMES_ES, FINGERS, GestureTemplate

WHITE = (245, 245, 245)
YELLOW = (0, 220, 255)
GREEN = (80, 220, 80)
GRAY = (190, 190, 190)


def _put_lines(img, lines, x, y, scale=0.55, color=WHITE, step=24):
    for line in lines:
        cv2.putText(img, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        y += step
    return y


def load_reference_image(path: str, size=(260, 190)):
    if os.path.exists(path):
        image = cv2.imread(path)
        if image is not None:
            return cv2.resize(image, size)
    canvas = np.full((size[1], size[0], 3), (52, 52, 52), dtype=np.uint8)
    cv2.rectangle(canvas, (4, 4), (size[0] - 5, size[1] - 5), (120, 120, 120), 1)
    cv2.putText(canvas, "REFERENCIA", (28, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.65, YELLOW, 2, cv2.LINE_AA)
    cv2.putText(canvas, "LSP PENDIENTE", (18, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
    return canvas


def draw_reference_panel(width: int, height: int, template: GestureTemplate, progress: str, app_mode: str):
    panel = np.full((height, width, 3), (30, 34, 42), dtype=np.uint8)
    cv2.putText(panel, "LSP TRAINER", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, YELLOW, 2, cv2.LINE_AA)
    cv2.putText(panel, f"Modo: {app_mode}", (24, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.62, WHITE, 1, cv2.LINE_AA)
    cv2.putText(panel, f"Progreso: {progress}", (24, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.62, WHITE, 1, cv2.LINE_AA)
    cv2.putText(panel, f"Seña actual: {template.label}", (24, 148), cv2.FONT_HERSHEY_SIMPLEX, 0.85, GREEN, 2, cv2.LINE_AA)
    evaluation_hidden = app_mode.startswith("EVALUACION")
    if evaluation_hidden:
        cv2.rectangle(panel, (24, 170), (24 + 260, 170 + 190), (52, 52, 52), -1)
        cv2.putText(panel, "SIN REFERENCIA", (48, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.65, YELLOW, 2, cv2.LINE_AA)
        cv2.putText(panel, "Realiza la seña", (48, 285), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
    else:
        ref = load_reference_image(template.reference_image)
        panel[170:170 + ref.shape[0], 24:24 + ref.shape[1]] = ref
    y = 390
    y = _put_lines(panel, [f"Categoría: {template.category}", f"Manos: {template.hands}", f"Tipo: {template.kind}", f"Estado ref.: {template.status}"], 24, y)
    y += 8
    y = _put_lines(panel, ["Cómo hacerlo:"], 24, y, 0.6, YELLOW)
    desc = template.description
    chunks = [desc[i:i + 46] for i in range(0, len(desc), 46)]
    y = _put_lines(panel, chunks[:4], 24, y, 0.5, WHITE, 21)
    y += 8
    extended = [FINGER_NAMES_ES[f] for f in FINGERS if template.fingers.get(f) and template.fingers[f].state == "extended"]
    flexed = [FINGER_NAMES_ES[f] for f in FINGERS if template.fingers.get(f) and template.fingers[f].state == "flexed"]
    y = _put_lines(panel, ["Extendidos: " + (", ".join(extended) or "No aplica")], 24, y, 0.48, WHITE, 21)
    y = _put_lines(panel, ["Flexionados: " + (", ".join(flexed) or "No aplica")], 24, y, 0.48, WHITE, 21)
    y = _put_lines(panel, ["Orientación: " + template.orientation], 24, y, 0.48, GRAY, 21)
    return panel
