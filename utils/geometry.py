"""Utilidades geométricas independientes de resolución."""
from __future__ import annotations

import math
from typing import Iterable, Sequence

Point = Sequence[float]


def distance(a: Point, b: Point) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def angle(a: Point, b: Point, c: Point) -> float:
    """Ángulo ABC en grados."""
    ba = [float(x) - float(y) for x, y in zip(a, b)]
    bc = [float(x) - float(y) for x, y in zip(c, b)]
    norm_ba = math.sqrt(sum(v * v for v in ba))
    norm_bc = math.sqrt(sum(v * v for v in bc))
    if norm_ba == 0 or norm_bc == 0:
        return 0.0
    cosine = sum(x * y for x, y in zip(ba, bc)) / (norm_ba * norm_bc)
    cosine = max(-1.0, min(1.0, cosine))
    return math.degrees(math.acos(cosine))


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def score_range(value: float, low: float, high: float, tolerance: float = 0.15) -> float:
    if low <= value <= high:
        return 1.0
    if value < low:
        return clamp01(1.0 - (low - value) / max(tolerance, 1e-6))
    return clamp01(1.0 - (value - high) / max(tolerance, 1e-6))


def average(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0
