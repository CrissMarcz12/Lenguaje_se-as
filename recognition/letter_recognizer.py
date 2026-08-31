from __future__ import annotations

from typing import Iterable, List
from config import CONFIDENCE_THRESHOLD, UNKNOWN_LABEL
from recognition.confidence import RecognitionResult
from utils.geometry import average, distance, score_range
from utils.landmarks import HandFeatures

LETTERS_READY = ["A", "B", "C", "D", "E", "F"]
LETTERS_TEMPLATES = list("GHIJKLMNÑOPQRSTUVWXYZ")


def _score_pose(hand: HandFeatures, extended: Iterable[str], folded: Iterable[str]) -> float:
    scores: List[float] = []
    for finger in extended:
        scores.append(1.0 if hand.finger_extended.get(finger) else 0.35)
        scores.append(score_range(hand.finger_curl.get(finger, 0), 1.35, 3.0, 0.45))
    for finger in folded:
        scores.append(1.0 if not hand.finger_extended.get(finger) else 0.25)
        scores.append(score_range(hand.finger_curl.get(finger, 0), 0.0, 1.45, 0.55))
    return average(scores)


def recognize_letter(hands: List[HandFeatures]) -> RecognitionResult:
    if len(hands) != 1:
        return RecognitionResult(required_hands=1, category="letra")
    hand = hands[0]
    n = hand.normalized
    thumb_index = distance(n[4], n[8])
    thumb_middle = distance(n[4], n[12])
    index_middle = distance(n[8], n[12])
    thumb_across_palm = distance(n[4], n[9])

    candidates = {
        "A": average([_score_pose(hand, [], ["index", "middle", "ring", "pinky"]), score_range(thumb_across_palm, 0.15, 1.15, 0.35)]),
        "B": average([_score_pose(hand, ["index", "middle", "ring", "pinky"], []), 1.0 if not hand.finger_extended["thumb"] else 0.5, score_range(index_middle, 0.0, 0.42, 0.25)]),
        "C": average([_score_pose(hand, [], []), score_range(thumb_index, 0.45, 1.25, 0.35), score_range(hand.finger_curl["index"], 1.05, 2.05, 0.35), score_range(hand.finger_curl["middle"], 1.05, 2.1, 0.35)]),
        "D": average([_score_pose(hand, ["index"], ["middle", "ring", "pinky"]), score_range(thumb_middle, 0.0, 0.58, 0.28)]),
        "E": average([_score_pose(hand, [], ["index", "middle", "ring", "pinky", "thumb"]), score_range(thumb_index, 0.0, 0.75, 0.35)]),
        "F": average([_score_pose(hand, ["middle", "ring", "pinky"], ["index"]), score_range(thumb_index, 0.0, 0.38, 0.25)]),
    }
    label, confidence = max(candidates.items(), key=lambda item: item[1])
    if confidence < CONFIDENCE_THRESHOLD:
        return RecognitionResult(UNKNOWN_LABEL, confidence, "letra", 1)
    return RecognitionResult(label, confidence, "letra", 1)
