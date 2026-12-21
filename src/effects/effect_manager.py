"""Менеджер активных визуальных эффектов."""

from __future__ import annotations

from typing import Callable

import numpy as np

from src.effects.base_effect import BaseEffect, EffectContext
from src.effects.chidori import ChidoriEffect
from src.effects.fireball import FireballEffect
from src.effects.shadow_clone import ShadowCloneEffect
from src.utils.logger import get_logger

logger = get_logger(__name__)

EFFECT_REGISTRY: dict[str, Callable[[float], BaseEffect]] = {
    "fireball": FireballEffect,
    "shadow_clone": ShadowCloneEffect,
    "chidori": ChidoriEffect,
}


class EffectManager:
    """Хранит список активных эффектов, обновляет и рендерит их по кадрам."""

    def __init__(self) -> None:
        self._active: list[BaseEffect] = []

    @property
    def needs_segmentation(self) -> bool:
        """Возвращает True, если хотя бы одному активному эффекту нужна маска сегментации."""
        return any(eff.requires_segmentation for eff in self._active)

    @property
    def active_count(self) -> int:
        return len(self._active)

    def clear(self) -> None:
        """Удаляет все запущенные эффекты."""
        self._active.clear()

    def trigger(self, effect_name: str, duration_sec: float = 3.5) -> bool:
        """Запускает эффект по строковому имени из jutsu.yaml."""
        factory = EFFECT_REGISTRY.get(effect_name)
        if factory is None:
            logger.warning("Неизвестный визуальный эффект: %s", effect_name)
            return False

        # Если такой же эффект уже запущен — заменяем его свежим экземпляром
        target_cls = type(factory(duration_sec))
        self._active = [e for e in self._active if not isinstance(e, target_cls)]
        self._active.append(factory(duration_sec))
        return True

    def update(self, dt: float, ctx: EffectContext) -> None:
        """Обновляет все активные эффекты и удаляет завершившиеся."""
        remaining: list[BaseEffect] = []
        for eff in self._active:
            eff.update(dt, ctx)
            if not eff.is_finished:
                remaining.append(eff)
        self._active = remaining

    def draw(self, frame_bgr: np.ndarray, ctx: EffectContext) -> np.ndarray:
        """Последовательно отрисовывает активные эффекты на кадре."""
        out = frame_bgr
        for eff in self._active:
            out = eff.draw(out, ctx)
        return out
