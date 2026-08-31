from __future__ import annotations

import cv2
from config import UNKNOWN_LABEL


def draw_bounding_box(image, hand_landmarks) -> None:
    h, w, _ = image.shape
    xs = [int(lm.x * w) for lm in hand_landmarks.landmark]
    ys = [int(lm.y * h) for lm in hand_landmarks.landmark]
    cv2.rectangle(image, (min(xs), min(ys)), (max(xs), max(ys)), (0, 180, 0), 2)


def put_panel(image, result, stable_result, mode: str, hands_count: int, fps: float, text_items, history) -> None:
    overlay = image.copy()
    cv2.rectangle(overlay, (10, 10), (520, 330), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.68, image, 0.32, 0, image)
    y = 42
    def line(label, value, color=(255, 255, 255), scale=0.7):
        nonlocal y
        cv2.putText(image, f"{label}: {value}", (25, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
        y += 30
    cv2.putText(image, "LSP RECOGNIZER", (25, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 255), 2, cv2.LINE_AA); y += 38
    shown_label = stable_result.label if stable_result.label != UNKNOWN_LABEL else UNKNOWN_LABEL
    line("Seña", shown_label, (80, 255, 80) if shown_label != UNKNOWN_LABEL else (180, 180, 180))
    line("Confianza", f"{stable_result.confidence * 100:.0f}%")
    line("Predicción", f"{result.label} ({result.confidence * 100:.0f}%)")
    line("Modo", mode)
    line("Manos", hands_count)
    line("FPS", f"{fps:.1f}")
    line("Texto", " ".join(text_items[-6:]), (255, 255, 0), 0.62)
    cv2.putText(image, "Historial:", (25, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2, cv2.LINE_AA); y += 25
    for item in list(history)[:4]:
        cv2.putText(image, item, (45, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (220, 220, 220), 1, cv2.LINE_AA); y += 23
    cv2.putText(image, "L/P/N/A modo | SPACE aceptar | C limpiar | R reiniciar | BACKSPACE borrar | ESC salir", (20, image.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
