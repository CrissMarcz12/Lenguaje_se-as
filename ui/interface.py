from __future__ import annotations

import cv2
import numpy as np

from analysis.finger_analyzer import wrong_fingers
from config import CAMERA_PANEL_WIDTH, REFERENCE_PANEL_WIDTH, TRAINER_HEIGHT
from ui.feedback_panel import draw_feedback
from ui.reference_panel import draw_reference_panel

FINGER_LANDMARKS = {
    "thumb": [1, 2, 3, 4],
    "index": [5, 6, 7, 8],
    "middle": [9, 10, 11, 12],
    "ring": [13, 14, 15, 16],
    "pinky": [17, 18, 19, 20],
}


def highlight_wrong_fingers(image, hand_landmarks, wrong):
    if not hand_landmarks:
        return
    h, w, _ = image.shape
    for finger in wrong:
        ids = FINGER_LANDMARKS.get(finger, [])
        for start, end in zip(ids, ids[1:]):
            a = hand_landmarks.landmark[start]
            b = hand_landmarks.landmark[end]
            cv2.line(image, (int(a.x * w), int(a.y * h)), (int(b.x * w), int(b.y * h)), (0, 0, 255), 5)
            cv2.putText(image, finger.upper(), (int(b.x * w), int(b.y * h)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)


def compose_trainer_frame(camera_frame, template, evaluation, prediction, hands_count, fps, progress, app_mode, stats):
    camera_panel = cv2.resize(camera_frame, (CAMERA_PANEL_WIDTH, TRAINER_HEIGHT))
    draw_feedback(camera_panel, evaluation, prediction, hands_count, fps, stats)
    reference_panel = draw_reference_panel(REFERENCE_PANEL_WIDTH, TRAINER_HEIGHT, template, progress, app_mode)
    return np.hstack([reference_panel, camera_panel])
