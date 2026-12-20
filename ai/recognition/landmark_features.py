"""Shared hand-landmark feature encoding for training and inference."""

from __future__ import annotations

import math


MAX_HANDS = 2
FEATURE_COUNT = MAX_HANDS * 21 * 3 + MAX_HANDS


def normalized_hand(landmarks: list[object]) -> list[float]:
    """Return wrist-relative, scale-normalized x/y/z for 21 landmarks."""
    wrist = landmarks[0]
    points = [(point.x - wrist.x, point.y - wrist.y, point.z - wrist.z) for point in landmarks]
    scale = max(math.sqrt(x * x + y * y + z * z) for x, y, z in points)
    if scale < 1e-8:
        scale = 1.0
    return [coordinate / scale for point in points for coordinate in point]


def features_for_result(result: object) -> list[float] | None:
    """Put left and right hands in fixed slots; return None if none detected."""
    slots: dict[str, list[float]] = {}
    for index, hand in enumerate(result.hand_landmarks[:MAX_HANDS]):
        side = "unknown"
        if index < len(result.handedness) and result.handedness[index]:
            side = result.handedness[index][0].category_name.lower()
        if side not in ("left", "right") or side in slots:
            side = "right" if "right" not in slots else "left"
        slots[side] = normalized_hand(hand)
    if not slots:
        return None

    vector: list[float] = []
    for side in ("left", "right"):
        hand_features = slots.get(side)
        vector.extend(hand_features if hand_features is not None else [0.0] * 63)
        vector.append(1.0 if hand_features is not None else 0.0)
    return vector
