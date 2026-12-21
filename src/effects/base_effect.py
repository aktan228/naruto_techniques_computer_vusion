"""Базовый абстрактный класс визуального эффекта и контекст кадра."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from src.vision.eye_tracker import EyeData
from src.vision.hand_tracker import HandData


@dataclass
class EffectContext:
    """Данные текущего кадра, передаваемые активным визуальным эффектам."""

    hands: list[HandData]
    person_mask: np.ndarray | None
    frame_width: int
    frame_height: int
    eyes: list[EyeData] = field(default_factory=list)

    def hands_center_px(self) -> tuple[int, int] | None:
        """Возвращает среднюю точку между ладонями (или центр единственной руки)."""
        if not self.hands:
            return None
        centers = [h.palm_center_px(self.frame_width, self.frame_height) for h in self.hands]
        cx = int(sum(p[0] for p in centers) / len(centers))
        cy = int(sum(p[1] for p in centers) / len(centers))
        return cx, cy

    def primary_hand_px(self) -> tuple[int, int] | None:
        """Возвращает центр главной (предпочтительно правой) руки для Чидори."""
        if not self.hands:
            return None
        for h in self.hands:
            if h.handedness == "Right":
                return h.palm_center_px(self.frame_width, self.frame_height)
        return self.hands[0].palm_center_px(self.frame_width, self.frame_height)


class BaseEffect(ABC):
    """Абстрактный базовый класс эффекта дзюцу."""

    requires_segmentation: bool = False
    requires_eyes: bool = False

    def __init__(self, duration_sec: float = 3.5) -> None:
        self.duration_sec = max(0.3, float(duration_sec))
        self.elapsed: float = 0.0

    @property
    def progress(self) -> float:
        """Нормированный прогресс времени жизни эффекта [0.0 .. 1.0]."""
        return min(1.0, self.elapsed / self.duration_sec)

    @property
    def is_finished(self) -> bool:
        """True, когда время действия эффекта истекло."""
        return self.elapsed >= self.duration_sec

    def update(self, dt: float, ctx: EffectContext) -> None:
        """Обновляет внутреннее состояние эффекта на шаге dt (сек)."""
        self.elapsed += max(0.0, dt)

    @abstractmethod
    def draw(self, frame_bgr: np.ndarray, ctx: EffectContext) -> np.ndarray:
        """Рисует эффект поверх BGR-кадра и возвращает модифицированный кадр."""
