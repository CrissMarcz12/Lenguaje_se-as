from __future__ import annotations

import cv2

from analysis.finger_analyzer import CORRECT, INCORRECT, IRRELEVANT
from data.gestures import FINGERS

COLORS = {CORRECT: (80, 230, 80), INCORRECT: (80, 80, 255), IRRELEVANT: (170, 170, 170)}


def draw_feedback(image, evaluation, prediction: str, hands_count: int, fps: float, stats: dict) -> None:
    state_color = (80, 230, 80) if evaluation.state == "CORRECTO" else (0, 220, 255) if evaluation.state == "CASI CORRECTO" else (80, 80, 255)
    cv2.rectangle(image, (10, 10), (image.shape[1] - 10, 188), (25, 25, 25), -1)
    cv2.putText(image, f"Predicción: {prediction}", (25, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.putText(image, f"Similitud: {evaluation.similarity * 100:.0f}%", (25, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.putText(image, f"Estado: {evaluation.state}", (25, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.85, state_color, 2, cv2.LINE_AA)
    cv2.putText(image, f"Manos detectadas: {hands_count}   FPS: {fps:.1f}", (25, 146), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(image, f"Aciertos: {stats['correct']}  Errores: {stats['errors']}", (25, 174), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 230, 230), 1, cv2.LINE_AA)

    y = 225
    cv2.putText(image, "Errores por dedo:", (25, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2, cv2.LINE_AA)
    y += 32
    for finger in FINGERS:
        item = evaluation.finger_feedback.get(finger)
        if not item:
            continue
        symbol = "OK" if item.status == CORRECT else "X" if item.status == INCORRECT else "-"
        cv2.putText(image, f"{item.display_name}: {symbol}  {item.message}", (35, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, COLORS[item.status], 1, cv2.LINE_AA)
        y += 26

    y += 8
    cv2.putText(image, "Corrección:", (25, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2, cv2.LINE_AA)
    y += 28
    suggestions = evaluation.suggestions[:5] or [evaluation.message]
    for suggestion in suggestions:
        cv2.putText(image, f"- {suggestion[:72]}", (35, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245), 1, cv2.LINE_AA)
        y += 24

    cv2.putText(image, "L/N/P categoria | M aprender | T practicar | E evaluacion | SPACE comprobar | ENTER siguiente | BACKSPACE volver | ESC salir", (20, image.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1, cv2.LINE_AA)
