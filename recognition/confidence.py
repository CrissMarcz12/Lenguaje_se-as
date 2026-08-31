"""Modelo simple de resultado y confianza."""
from __future__ import annotations

from dataclasses import dataclass
from config import UNKNOWN_LABEL


@dataclass(frozen=True)
class RecognitionResult:
    label: str = UNKNOWN_LABEL
    confidence: float = 0.0
    category: str = "desconocido"
    required_hands: int = 0
    is_dynamic: bool = False

    @property
    def is_known(self) -> bool:
        return self.label != UNKNOWN_LABEL and self.confidence > 0
