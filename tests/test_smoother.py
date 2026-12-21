"""Тесты временного сглаживателя предсказаний PredictionSmoother."""

from __future__ import annotations

import unittest

from src.recognition.smoother import PredictionSmoother


class TestPredictionSmoother(unittest.TestCase):
    def test_low_confidence_filtered_as_none(self) -> None:
        smoother = PredictionSmoother(
            window_size=4,
            min_consensus=3,
            confidence_threshold=0.75,
            hold_time_sec=0.2,
        )
        for step in range(5):
            out = smoother.update("tiger", 0.55, now=step * 0.1)
            self.assertEqual(out.stable_label, "none")
            self.assertIsNone(out.committed_seal)

    def test_commits_seal_once_after_hold_duration(self) -> None:
        smoother = PredictionSmoother(
            window_size=4,
            min_consensus=3,
            confidence_threshold=0.7,
            hold_time_sec=0.3,
        )
        commits: list[str] = []
        # Набираем консенсус и удерживаем 0.5 с
        for idx in range(8):
            out = smoother.update("ram", 0.92, now=idx * 0.1)
            if out.committed_seal is not None:
                commits.append(out.committed_seal)

        self.assertEqual(commits, ["ram"])

    def test_switching_seal_allows_next_commit(self) -> None:
        smoother = PredictionSmoother(
            window_size=3,
            min_consensus=2,
            confidence_threshold=0.7,
            hold_time_sec=0.15,
        )
        commits: list[str] = []
        timeline = [
            ("ram", 0.9, 0.00),
            ("ram", 0.9, 0.05),
            ("ram", 0.9, 0.22),
            ("tiger", 0.95, 0.30),
            ("tiger", 0.95, 0.35),
            ("tiger", 0.95, 0.55),
        ]
        for lbl, conf, ts in timeline:
            out = smoother.update(lbl, conf, now=ts)
            if out.committed_seal is not None:
                commits.append(out.committed_seal)

        self.assertEqual(commits, ["ram", "tiger"])


if __name__ == "__main__":
    unittest.main()
