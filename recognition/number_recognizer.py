from __future__ import annotations

from typing import Dict, List
from config import CONFIDENCE_THRESHOLD, UNKNOWN_LABEL
from recognition.confidence import RecognitionResult
from utils.geometry import average, distance, score_range
from utils.landmarks import HandFeatures

NUMBER_PATTERNS: Dict[str, Dict[str, List[str]]] = {
    "0": {"up": [], "down": ["index", "middle", "ring", "pinky"]},
    "1": {"up": ["index"], "down": ["middle", "ring", "pinky"]},
    "2": {"up": ["index", "middle"], "down": ["ring", "pinky"]},
    "3": {"up": ["index", "middle", "ring"], "down": ["pinky"]},
    "4": {"up": ["index", "middle", "ring", "pinky"], "down": ["thumb"]},
    "5": {"up": ["thumb", "index", "middle", "ring", "pinky"], "down": []},
}

TWO_HAND_NUMBERS = {"6": (5, 1), "7": (5, 2), "8": (5, 3), "9": (5, 4), "10": (5, 5)}


def _finger_count(hand: HandFeatures) -> int:
    return sum(1 for value in hand.finger_extended.values() if value)


def _pattern_score(hand: HandFeatures, up: List[str], down: List[str]) -> float:
    scores = []
    for finger in up:
        scores.append(1.0 if hand.finger_extended[finger] else 0.2)
    for finger in down:
        scores.append(1.0 if not hand.finger_extended[finger] else 0.2)
    if "thumb" not in up and "thumb" not in down:
        scores.append(0.85 if not hand.finger_extended["thumb"] else 0.55)
    return average(scores)


def recognize_number(hands: List[HandFeatures]) -> RecognitionResult:
    if not hands:
        return RecognitionResult(category="numero")
    candidates = {}
    if len(hands) == 1:
        hand = hands[0]
        for label, pattern in NUMBER_PATTERNS.items():
            candidates[label] = _pattern_score(hand, pattern["up"], pattern["down"])
        # 0 exige forma cerrada y contacto pulgar-índice para evitar confundirlo con puño/letra A.
        candidates["0"] = average([candidates["0"], score_range(distance(hand.normalized[4], hand.normalized[8]), 0.0, 0.45, 0.22)])
    elif len(hands) == 2:
        counts = sorted([_finger_count(hand) for hand in hands], reverse=True)
        for label, expected in TWO_HAND_NUMBERS.items():
            candidates[label] = average([1.0 if counts[0] == expected[0] else 0.25, 1.0 if counts[1] == expected[1] else 0.25])
    else:
        return RecognitionResult(category="numero")
    label, confidence = max(candidates.items(), key=lambda item: item[1])
    if confidence < CONFIDENCE_THRESHOLD:
        return RecognitionResult(UNKNOWN_LABEL, confidence, "numero", len(hands))
    return RecognitionResult(label, confidence, "numero", len(hands))
