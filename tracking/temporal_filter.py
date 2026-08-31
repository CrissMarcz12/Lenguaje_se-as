from __future__ import annotations

import time
from collections import deque
from typing import Deque, List
from config import DEBOUNCE_SECONDS, HISTORY_SIZE

class TemporalState:
    def __init__(self) -> None:
        self.accepted_text: List[str] = []
        self.history: Deque[str] = deque(maxlen=HISTORY_SIZE)
        self.last_label = ""
        self.last_time = 0.0

    def can_accept(self, label: str) -> bool:
        now = time.monotonic()
        return label and (label != self.last_label or now - self.last_time >= DEBOUNCE_SECONDS)

    def accept(self, label: str) -> bool:
        if not self.can_accept(label):
            return False
        self.accepted_text.append(label)
        self.history.appendleft(label)
        self.last_label = label
        self.last_time = time.monotonic()
        return True

    def backspace(self) -> None:
        if self.accepted_text:
            self.accepted_text.pop()

    def clear_text(self) -> None:
        self.accepted_text.clear()

    def reset(self) -> None:
        self.accepted_text.clear(); self.history.clear(); self.last_label = ""; self.last_time = 0.0
