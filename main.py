from __future__ import annotations

import time
import cv2
import mediapipe as mp

from analysis.gesture_comparator import GestureEvaluation, evaluate_static_gesture
from config import (CAMERA_INDEX, DEFAULT_MODE, EVALUATION_MODE, FRAME_HEIGHT, FRAME_WIDTH, LEARNING_MODE,
                    MAX_NUM_HANDS, MIN_DETECTION_CONFIDENCE, MIN_TRACKING_CONFIDENCE, PRACTICE_MODE,
                    TRAINER_BUFFER_SIZE, TRAINER_MIN_STABLE_FRAMES, UNKNOWN_LABEL)
from data.gestures import ALL_SEQUENCE, GESTURES, LETTER_SEQUENCE, NUMBER_SEQUENCE, WORD_SEQUENCE
from recognition.confidence import RecognitionResult
from recognition.letter_recognizer import recognize_letter
from recognition.number_recognizer import recognize_number
from recognition.word_recognizer import WordRecognizer
from tracking.gesture_buffer import GestureBuffer
from ui.interface import compose_trainer_frame, highlight_wrong_fingers
from utils.drawing import draw_bounding_box
from utils.landmarks import build_hand_features

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_hands = mp.solutions.hands

SEQUENCES = {"letras": LETTER_SEQUENCE, "numeros": NUMBER_SEQUENCE, "palabras": WORD_SEQUENCE, "todo": ALL_SEQUENCE}


def classify(hands, category: str, word_recognizer: WordRecognizer) -> RecognitionResult:
    if not hands:
        return RecognitionResult()
    if category == "letras":
        return recognize_letter(hands)
    if category == "numeros":
        return recognize_number(hands)
    if category == "palabras":
        return word_recognizer.recognize(hands)
    candidates = [recognize_letter(hands), recognize_number(hands), word_recognizer.recognize(hands)]
    return max(candidates, key=lambda item: item.confidence)


class TrainerSession:
    def __init__(self) -> None:
        self.app_mode = LEARNING_MODE
        self.category = "letras"
        self.sequence = SEQUENCES[self.category]
        self.index = 0
        self.correct = 0
        self.errors = 0
        self.buffer = GestureBuffer(size=TRAINER_BUFFER_SIZE, min_frames=TRAINER_MIN_STABLE_FRAMES)
        self.word_recognizer = WordRecognizer()

    @property
    def template(self):
        return GESTURES[self.sequence[self.index]]

    def progress(self) -> str:
        return f"{self.index + 1} / {len(self.sequence)}"

    def stats(self) -> dict:
        return {"correct": self.correct, "errors": self.errors}

    def set_category(self, category: str) -> None:
        self.category = category
        self.sequence = SEQUENCES[category]
        self.index = 0
        self.buffer.clear()

    def set_mode(self, app_mode: str) -> None:
        self.app_mode = app_mode
        self.buffer.clear()

    def next(self) -> None:
        self.index = (self.index + 1) % len(self.sequence)
        self.buffer.clear()

    def previous(self) -> None:
        self.index = (self.index - 1) % len(self.sequence)
        self.buffer.clear()

    def repeat(self) -> None:
        self.buffer.clear()

    def clear(self) -> None:
        self.correct = 0
        self.errors = 0
        self.buffer.clear()
        self.word_recognizer.reset()

    def check(self, evaluation: GestureEvaluation) -> None:
        if evaluation.state == "CORRECTO":
            self.correct += 1
            self.next()
        elif evaluation.state in {"CASI CORRECTO", "INCORRECTO"}:
            self.errors += 1


def draw_mediapipe(image, results):
    last_landmarks = None
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            last_landmarks = hand_landmarks
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                                      mp_drawing_styles.get_default_hand_landmarks_style(),
                                      mp_drawing_styles.get_default_hand_connections_style())
            draw_bounding_box(image, hand_landmarks)
    return last_landmarks


def main() -> None:
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    session = TrainerSession()
    previous_time = time.monotonic()
    fps = 0.0

    with mp_hands.Hands(model_complexity=1, min_detection_confidence=MIN_DETECTION_CONFIDENCE,
                        min_tracking_confidence=MIN_TRACKING_CONFIDENCE, max_num_hands=MAX_NUM_HANDS) as hands_detector:
        while cap.isOpened():
            success, image = cap.read()
            if not success:
                break
            image = cv2.flip(image, 1)
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands_detector.process(rgb)
            rgb.flags.writeable = True

            hand_features = []
            handedness = [item.classification[0].label for item in results.multi_handedness] if results.multi_handedness else []
            last_landmarks = draw_mediapipe(image, results)
            if results.multi_hand_landmarks:
                for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    label = handedness[idx] if idx < len(handedness) else "Unknown"
                    hand_features.append(build_hand_features(hand_landmarks, label))

            raw_prediction = classify(hand_features, session.category, session.word_recognizer)
            template = session.template
            evaluation = evaluate_static_gesture(template, hand_features)
            stable_result = session.buffer.update(evaluation.as_result())
            if stable_result.label != template.label:
                # Mantiene feedback detallado del frame actual, pero evita confirmar por un solo frame.
                if evaluation.state == "CORRECTO":
                    evaluation = GestureEvaluation(template.label, evaluation.similarity, "CASI CORRECTO", evaluation.confidence, "Mantén la seña unos frames más.", evaluation.finger_feedback, evaluation.errors, ["Mantén la posición para estabilizar la detección."], evaluation.wrong_fingers)

            highlight_wrong_fingers(image, last_landmarks, evaluation.wrong_fingers)
            now = time.monotonic()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - previous_time, 1e-6)) if fps else 1.0 / max(now - previous_time, 1e-6)
            previous_time = now

            shown_mode = session.app_mode
            if session.app_mode == PRACTICE_MODE:
                shown_mode = "PRACTICAR - mira la referencia y realiza la seña"
            elif session.app_mode == EVALUATION_MODE:
                shown_mode = f"EVALUACION - realiza: {template.label}"
            frame = compose_trainer_frame(image, template, evaluation, raw_prediction.label or UNKNOWN_LABEL, len(hand_features), fps, session.progress(), shown_mode, session.stats())
            cv2.imshow("LSP TRAINER", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key in (ord("l"), ord("L")):
                session.set_category("letras")
            elif key in (ord("n"), ord("N")):
                session.set_category("numeros")
            elif key in (ord("p"), ord("P")):
                session.set_category("palabras")
            elif key in (ord("m"), ord("M")):
                session.set_mode(LEARNING_MODE)
            elif key in (ord("e"), ord("E")):
                session.set_mode(EVALUATION_MODE)
            elif key in (ord("t"), ord("T")):
                session.set_mode(PRACTICE_MODE)
            elif key in (ord("r"), ord("R")):
                session.repeat()
            elif key in (ord("c"), ord("C")):
                session.clear()
            elif key in (8, 127):
                session.previous()
            elif key in (13, 10):
                session.next()
            elif key == 32:
                session.check(evaluation)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
