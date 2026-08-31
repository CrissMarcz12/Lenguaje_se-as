"""Normalización y extracción de características de landmarks de MediaPipe."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

from .geometry import angle, distance

WRIST = 0
THUMB = [1, 2, 3, 4]
INDEX = [5, 6, 7, 8]
MIDDLE = [9, 10, 11, 12]
RING = [13, 14, 15, 16]
PINKY = [17, 18, 19, 20]
FINGERS = {
    "thumb": THUMB,
    "index": INDEX,
    "middle": MIDDLE,
    "ring": RING,
    "pinky": PINKY,
}
PALM_POINTS = [0, 1, 5, 9, 13, 17]


@dataclass(frozen=True)
class HandFeatures:
    handedness: str
    raw: List[Tuple[float, float, float]]
    normalized: List[Tuple[float, float, float]]
    palm_center: Tuple[float, float, float]
    scale: float
    finger_extended: Dict[str, bool]
    finger_curl: Dict[str, float]
    joint_angles: Dict[str, float]
    distances: Dict[str, float]

    def vector(self) -> List[float]:
        return [coord for point in self.normalized for coord in point]


def _point_tuple(landmark) -> Tuple[float, float, float]:
    return (float(landmark.x), float(landmark.y), float(getattr(landmark, "z", 0.0)))


def palm_center(points: Sequence[Sequence[float]]) -> Tuple[float, float, float]:
    return tuple(sum(points[i][axis] for i in PALM_POINTS) / len(PALM_POINTS) for axis in range(3))


def hand_scale(points: Sequence[Sequence[float]], center: Sequence[float]) -> float:
    palm_width = distance(points[5], points[17])
    wrist_middle = distance(points[0], points[9])
    spread = max(distance(point, center) for point in points)
    return max(palm_width, wrist_middle, spread, 1e-6)


def build_hand_features(hand_landmarks, handedness: str = "Unknown") -> HandFeatures:
    raw = [_point_tuple(lm) for lm in hand_landmarks.landmark]
    center = palm_center(raw)
    scale = hand_scale(raw, center)
    normalized = [tuple((point[axis] - center[axis]) / scale for axis in range(3)) for point in raw]

    finger_extended = {}
    finger_curl = {}
    joint_angles = {}
    distances = {}
    for name, ids in FINGERS.items():
        mcp, pip, dip, tip = ids
        tip_to_wrist = distance(normalized[tip], normalized[WRIST])
        pip_to_wrist = distance(normalized[pip], normalized[WRIST])
        finger_extended[name] = tip_to_wrist > pip_to_wrist * (1.08 if name != "thumb" else 1.02)
        curl = distance(normalized[tip], normalized[mcp]) / max(distance(normalized[pip], normalized[mcp]), 1e-6)
        finger_curl[name] = curl
        joint_angles[f"{name}_pip"] = angle(normalized[mcp], normalized[pip], normalized[dip])
        joint_angles[f"{name}_dip"] = angle(normalized[pip], normalized[dip], normalized[tip])
        distances[f"{name}_tip_to_wrist"] = tip_to_wrist

    for a_name, a_ids in FINGERS.items():
        for b_name, b_ids in FINGERS.items():
            if a_name < b_name:
                distances[f"{a_name}_{b_name}_tips"] = distance(normalized[a_ids[-1]], normalized[b_ids[-1]])

    return HandFeatures(handedness, raw, normalized, center, scale, finger_extended, finger_curl, joint_angles, distances)


def landmarks_to_feature_vector(hands: Iterable[HandFeatures]) -> List[float]:
    """Vector plano x1,y1,z1... listo para KNN/SVM/RF/MLP futuros."""
    vector: List[float] = []
    for hand in hands:
        vector.extend(hand.vector())
    return vector
