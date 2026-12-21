"""Временная фильтрация (majority vote + порог уверенности + удержание печати)."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import time


@dataclass
class SmootherOutput:
    """Состояние сглаживателя на текущем кадре."""

    raw_label: str
    raw_confidence: float
    stable_label: str
    stable_confidence: float
    hold_progress: float       # [0.0 .. 1.0] прогресс удержания до фиксации печати
    committed_seal: str | None # заполняется ровно в тот кадр, когда печать засчитана


class PredictionSmoother:
    """Убирает дребезг классификатора по скользящему окну кадров и времени удержания."""

    def __init__(
        self,
        window_size: int = 8,
        min_consensus: int = 5,
        confidence_threshold: float = 0.72,
        hold_time_sec: float = 0.28,
    ) -> None:
        self.window_size = max(1, window_size)
        self.min_consensus = max(1, min(min_consensus, self.window_size))
        self.confidence_threshold = float(confidence_threshold)
        self.hold_time_sec = max(0.0, float(hold_time_sec))

        self._history: deque[tuple[str, float]] = deque(maxlen=self.window_size)
        self._active_candidate: str = "none"
        self._candidate_since: float = 0.0
        self._committed_for_current_hold: bool = False

    def reset(self) -> None:
        """Полный сброс окна и таймера удержания."""
        self._history.clear()
        self._active_candidate = "none"
        self._candidate_since = 0.0
        self._committed_for_current_hold = False

    def update(
        self,
        label: str,
        confidence: float,
        now: float | None = None,
    ) -> SmootherOutput:
        """Добавляет новое предсказание и проверяет фиксацию печати."""
        timestamp = time.monotonic() if now is None else now
        effective_label = label if confidence >= self.confidence_threshold else "none"
        self._history.append((effective_label, float(confidence)))

        counts = Counter(lbl for lbl, _ in self._history)
        top_label, top_count = counts.most_common(1)[0]

        if top_count >= self.min_consensus:
            stable_label = top_label
            matching_confs = [c for lbl, c in self._history if lbl == top_label]
            stable_conf = sum(matching_confs) / len(matching_confs)
        else:
            stable_label = "none"
            stable_conf = 0.0

        # Отслеживание непрерывного удержания печати
        if stable_label != self._active_candidate:
            self._active_candidate = stable_label
            self._candidate_since = timestamp
            self._committed_for_current_hold = False

        committed_seal: str | None = None
        hold_progress = 0.0

        if stable_label != "none":
            elapsed = max(0.0, timestamp - self._candidate_since)
            if self.hold_time_sec <= 1e-6:
                hold_progress = 1.0
            else:
                hold_progress = min(1.0, elapsed / self.hold_time_sec)

            if hold_progress >= 1.0 and not self._committed_for_current_hold:
                committed_seal = stable_label
                self._committed_for_current_hold = True

        return SmootherOutput(
            raw_label=label,
            raw_confidence=float(confidence),
            stable_label=stable_label,
            stable_confidence=float(stable_conf),
            hold_progress=float(hold_progress),
            committed_seal=committed_seal,
        )
