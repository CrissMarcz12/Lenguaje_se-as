from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from data.gestures import FINGER_NAMES_ES, FINGERS, FingerRule
from utils.landmarks import HandFeatures

CORRECT = "CORRECTO"
INCORRECT = "INCORRECTO"
IRRELEVANT = "NO RELEVANTE"

@dataclass(frozen=True)
class FingerFeedback:
    finger: str
    display_name: str
    expected: str
    actual_extended: bool
    status: str
    message: str
    score: float


def analyze_fingers(hand: HandFeatures, rules: Dict[str, FingerRule]) -> Dict[str, FingerFeedback]:
    feedback: Dict[str, FingerFeedback] = {}
    for finger in FINGERS:
        rule = rules.get(finger, FingerRule("irrelevant"))
        actual = hand.finger_extended.get(finger, False)
        if rule.state == "irrelevant":
            feedback[finger] = FingerFeedback(finger, FINGER_NAMES_ES[finger], rule.state, actual, IRRELEVANT, "No relevante para esta seña.", 1.0)
        elif rule.state == "extended":
            ok = actual
            feedback[finger] = FingerFeedback(finger, FINGER_NAMES_ES[finger], rule.state, actual, CORRECT if ok else INCORRECT, "Correcto." if ok else rule.hint, 1.0 if ok else 0.0)
        elif rule.state == "flexed":
            ok = not actual
            feedback[finger] = FingerFeedback(finger, FINGER_NAMES_ES[finger], rule.state, actual, CORRECT if ok else INCORRECT, "Correcto." if ok else rule.hint, 1.0 if ok else 0.0)
        else:
            feedback[finger] = FingerFeedback(finger, FINGER_NAMES_ES[finger], rule.state, actual, IRRELEVANT, "Regla no reconocida.", 1.0)
    return feedback


def wrong_fingers(feedback: Dict[str, FingerFeedback]) -> List[str]:
    return [finger for finger, item in feedback.items() if item.status == INCORRECT]
