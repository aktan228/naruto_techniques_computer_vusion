"""Тесты извлечения и инвариантности признаков рук."""

from __future__ import annotations

import unittest

import numpy as np

from src.vision.features import FEATURE_DIM, extract_features, feature_names
from src.vision.hand_tracker import HandData


def _make_hand(
    handedness: str = "Left",
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: float = 1.0,
) -> HandData:
    base_landmarks = []
    ox, oy, oz = offset
    for idx in range(21):
        x = ox + scale * (0.02 * idx)
        y = oy + scale * (0.015 * (idx % 5))
        z = oz + scale * (0.005 * (idx % 3))
        base_landmarks.append((x, y, z))
    return HandData(handedness=handedness, score=0.95, landmarks=base_landmarks, raw_landmarks=None)


class TestFeatures(unittest.TestCase):
    def test_empty_hands_returns_zeros(self) -> None:
        vec = extract_features([])
        self.assertEqual(vec.shape, (FEATURE_DIM,))
        self.assertTrue(np.allclose(vec, 0.0))

    def test_feature_names_match_dimension(self) -> None:
        names = feature_names()
        self.assertEqual(len(names), FEATURE_DIM)
        self.assertEqual(len(set(names)), FEATURE_DIM)

    def test_translation_and_scale_invariance_single_hand(self) -> None:
        h1 = _make_hand("Left", offset=(0.1, 0.2, 0.0), scale=1.0)
        h2 = _make_hand("Left", offset=(0.6, 0.5, -0.1), scale=2.5)
        v1 = extract_features([h1])
        v2 = extract_features([h2])
        self.assertTrue(np.allclose(v1, v2, atol=1e-5))

    def test_two_hands_populates_inter_hand_features(self) -> None:
        left = _make_hand("Left", offset=(0.2, 0.4, 0.0), scale=1.0)
        right = _make_hand("Right", offset=(0.6, 0.4, 0.0), scale=1.0)
        vec = extract_features([left, right])
        # Флаги присутствия L, R и both_present
        self.assertEqual(vec[0], 1.0)
        self.assertEqual(vec[78], 1.0)
        self.assertEqual(vec[156], 1.0)
        self.assertGreater(vec[160], 0.0)  # wrist_dist > 0


if __name__ == "__main__":
    unittest.main()
