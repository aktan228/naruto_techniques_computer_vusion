"""Счётчик FPS со скользящим окном."""

from __future__ import annotations

from collections import deque
import time


class FPSCounter:
    """Вычисляет сглаженный FPS по последним кадрам."""

    def __init__(self, window_size: int = 30) -> None:
        self._timestamps: deque[float] = deque(maxlen=max(2, window_size))
        self._last_time: float = time.perf_counter()
        self._dt: float = 1.0 / 30.0

    def tick(self) -> float:
        """Отмечает новый кадр и возвращает текущее значение FPS."""
        now = time.perf_counter()
        self._dt = max(1e-4, min(0.25, now - self._last_time))
        self._last_time = now
        self._timestamps.append(now)
        return self.fps

    @property
    def dt(self) -> float:
        """Время (в секундах), прошедшее с предыдущего кадра."""
        return self._dt

    @property
    def fps(self) -> float:
        """Текущий сглаженный FPS."""
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 1e-6:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed
