from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from analysis.finger_analyzer import FingerFeedback, analyze_fingers, wrong_fingers
from config import ALMOST_CORRECT_THRESHOLD, CORRECT_THRESHOLD, UNKNOWN_LABEL
from data.gestures import GestureTemplate
from recognition.confidence import RecognitionResult
from utils.geometry import average, distance
from utils.landmarks import HandFeatures

@dataclass(frozen=True)
class GestureEvaluation:
    label: str
    similarity: float
    state: str
    confidence: float
    message: str
    finger_feedback: Dict[str, FingerFeedback] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    wrong_fingers: List[str] = field(default_factory=list)

    def as_result(self) -> RecognitionResult:
        if self.state == "INCORRECTO":
            return RecognitionResult(UNKNOWN_LABEL, self.confidence, "trainer")
        return RecognitionResult(self.label, self.confidence, "trainer")


def _relation_score(hand: HandFeatures, relation) -> tuple[float, str | None]:
    value = distance(hand.normalized[relation.points[0]], hand.normalized[relation.points[1]])
    if relation.expected == "close":
        score = 1.0 if value <= relation.threshold else max(0.0, 1.0 - (value - relation.threshold) / max(relation.threshold, 1e-6))
    else:
        score = 1.0 if value >= relation.threshold else max(0.0, value / max(relation.threshold, 1e-6))
    return score, None if score >= 0.85 else relation.hint


def evaluate_static_gesture(template: GestureTemplate, hands: List[HandFeatures]) -> GestureEvaluation:
    errors: List[str] = []
    suggestions: List[str] = []
    if template.status != "implemented":
        return GestureEvaluation(template.label, 0.0, "PENDIENTE", 0.0, "Pendiente de referencia LSP validada.", errors=["Referencia LSP dinámica pendiente"], suggestions=["Agrega una referencia LSP validada antes de evaluar esta seña."])
    if len(hands) != template.hands:
        return GestureEvaluation(template.label, 0.0, "INCORRECTO", 0.0, f"Se requieren {template.hands} mano(s).", errors=[f"Manos detectadas: {len(hands)}"], suggestions=[f"Muestra {template.hands} mano(s) frente a la cámara."])
    if template.hands == 2:
        # Para números 6-9 se comparan conteos de dedos extendidos de ambas manos.
        target = int(template.label)
        expected = sorted([5, target - 5], reverse=True)
        counts = sorted([sum(1 for value in hand.finger_extended.values() if value) for hand in hands], reverse=True)
        score = average([1.0 if counts[i] == expected[i] else 0.0 for i in range(2)])
        state = "CORRECTO" if score >= CORRECT_THRESHOLD else "CASI CORRECTO" if score >= ALMOST_CORRECT_THRESHOLD else "INCORRECTO"
        if state != "CORRECTO":
            errors.append(f"Dedos extendidos esperados por mano: {expected}; detectados: {counts}")
            suggestions.append(f"Forma {expected[0]} con una mano y {expected[1]} con la otra.")
        return GestureEvaluation(template.label, score, state, score, "Evaluación de dos manos.", errors=errors, suggestions=suggestions)

    hand = hands[0]
    finger_feedback = analyze_fingers(hand, template.fingers)
    finger_scores = [item.score for item in finger_feedback.values() if item.status != "NO RELEVANTE"]
    relation_scores = []
    for relation in template.relations:
        score, hint = _relation_score(hand, relation)
        relation_scores.append(score)
        if hint:
            errors.append(relation.name)
            suggestions.append(hint)
    for item in finger_feedback.values():
        if item.status == "INCORRECTO":
            errors.append(f"{item.display_name}: {item.message}")
            suggestions.append(item.message)
    similarity = average(finger_scores + relation_scores) if finger_scores or relation_scores else 0.0
    state = "CORRECTO" if similarity >= CORRECT_THRESHOLD else "CASI CORRECTO" if similarity >= ALMOST_CORRECT_THRESHOLD else "INCORRECTO"
    message = "Excelente, mantén la posición." if state == "CORRECTO" else "Ajusta los dedos indicados."
    return GestureEvaluation(template.label, similarity, state, similarity, message, finger_feedback, errors, suggestions, wrong_fingers(finger_feedback))
