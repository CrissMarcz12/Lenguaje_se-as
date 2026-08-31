from __future__ import annotations

from collections import Counter, deque
from typing import Deque
from config import BUFFER_SIZE, MIN_STABLE_FRAMES, STABLE_CONFIDENCE_THRESHOLD, UNKNOWN_LABEL
from recognition.confidence import RecognitionResult

class GestureBuffer:
    def __init__(self, size: int = BUFFER_SIZE, min_frames: int = MIN_STABLE_FRAMES) -> None:
        self.predictions: Deque[RecognitionResult] = deque(maxlen=size)
        self.min_frames = min_frames

    def clear(self) -> None:
        self.predictions.clear()

    def update(self, result: RecognitionResult) -> RecognitionResult:
        self.predictions.append(result)
        known = [r for r in self.predictions if r.label != UNKNOWN_LABEL and r.confidence >= STABLE_CONFIDENCE_THRESHOLD]
        if len(known) < self.min_frames:
            return RecognitionResult(category=result.category, required_hands=result.required_hands)
        label, count = Counter(r.label for r in known).most_common(1)[0]
        if count < self.min_frames or count / len(self.predictions) < 0.58:
            return RecognitionResult(category=result.category, required_hands=result.required_hands)
        confidence = sum(r.confidence for r in known if r.label == label) / count
        category = next(r.category for r in reversed(known) if r.label == label)
        return RecognitionResult(label, confidence, category, result.required_hands, result.is_dynamic)
