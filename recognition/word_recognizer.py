from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Tuple
from config import CONFIDENCE_THRESHOLD, UNKNOWN_LABEL
from recognition.confidence import RecognitionResult
from utils.geometry import average, distance, score_range
from utils.landmarks import HandFeatures, landmarks_to_feature_vector

STATIC_WORDS = ["SÍ", "BIEN", "MAL", "AGUA"]
DYNAMIC_WORDS = ["HOLA", "ADIÓS", "NO", "GRACIAS", "POR FAVOR", "CÓMO ESTÁS", "NOMBRE", "AYUDA", "COMIDA", "CAFÉ", "BEBÉ"]
WORD_TEMPLATES = {word: {"status": "plantilla", "needs_lsp_samples": True} for word in DYNAMIC_WORDS}

class DynamicRecognizer:
    """Analiza trayectorias; deja plantillas explícitas para señas LSP que requieren datos reales."""
    def __init__(self, max_frames: int = 18) -> None:
        self.frames: Deque[List[float]] = deque(maxlen=max_frames)
        self.centers: Deque[Tuple[float, float]] = deque(maxlen=max_frames)

    def update(self, hands: List[HandFeatures]) -> None:
        self.frames.append(landmarks_to_feature_vector(hands))
        if hands:
            self.centers.append((hands[0].palm_center[0], hands[0].palm_center[1]))

    def reset(self) -> None:
        self.frames.clear(); self.centers.clear()

    def recognize(self, hands: List[HandFeatures]) -> RecognitionResult:
        self.update(hands)
        # Plantillas: no se devuelve HOLA/ADIOS/etc. sin muestras LSP validadas.
        return RecognitionResult(UNKNOWN_LABEL, 0.0, "palabra", len(hands), is_dynamic=True)


def _recognize_static_word(hands: List[HandFeatures]) -> RecognitionResult:
    if len(hands) != 1:
        return RecognitionResult(category="palabra", required_hands=1)
    hand = hands[0]
    n = hand.normalized
    candidates: Dict[str, float] = {
        "BIEN": average([1.0 if hand.finger_extended["thumb"] else 0.2, 1.0 if not hand.finger_extended["index"] else 0.35, 1.0 if not hand.finger_extended["middle"] else 0.35]),
        "MAL": average([1.0 if hand.finger_extended[f] else 0.2 for f in ["index", "middle", "ring", "pinky"]] + [0.8 if not hand.finger_extended["thumb"] else 0.5]),
        "AGUA": average([1.0 if hand.finger_extended[f] else 0.25 for f in ["index", "middle", "ring"]] + [1.0 if not hand.finger_extended["pinky"] else 0.25]),
        "SÍ": average([1.0 if not hand.finger_extended[f] else 0.2 for f in ["index", "middle", "ring", "pinky"]] + [score_range(distance(n[4], n[8]), 0.25, 0.95, 0.3)]),
    }
    label, confidence = max(candidates.items(), key=lambda item: item[1])
    # Estas reglas son solo heurísticas estáticas y se mantienen conservadoras.
    if confidence < max(CONFIDENCE_THRESHOLD, 0.82):
        return RecognitionResult(UNKNOWN_LABEL, confidence, "palabra", 1)
    return RecognitionResult(label, confidence, "palabra", 1)

class WordRecognizer:
    def __init__(self) -> None:
        self.dynamic = DynamicRecognizer()

    def reset(self) -> None:
        self.dynamic.reset()

    def recognize(self, hands: List[HandFeatures]) -> RecognitionResult:
        static_result = _recognize_static_word(hands)
        dynamic_result = self.dynamic.recognize(hands)
        return static_result if static_result.confidence >= dynamic_result.confidence else dynamic_result
