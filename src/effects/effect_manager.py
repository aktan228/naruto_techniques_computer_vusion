
"""Менеджер активных визуальных эффектов."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from src.effects.base_effect import BaseEffect, EffectContext
from src.effects.amaterasu import AmaterasuEffect
from src.effects.chidori import ChidoriEffect
from src.effects.fireball import FireballEffect
from src.effects.shadow_clone import ShadowCloneEffect
from src.effects.hosenka import HosenkaEffect
from src.effects.ryuka import RyukaEffect
from src.effects.kagutsuchi import KagutsuchiEffect
from src.effects.sharingan import SharinganEffect
from src.ui.gpu_renderer import GPUShaderUniforms
from src.utils.logger import get_logger
from src.vision.eye_tracker import EyeData
from src.vision.hand_tracker import HandData

logger = get_logger(__name__)

EFFECT_REGISTRY: dict[str, Callable[[float], BaseEffect]] = {
    "amaterasu": AmaterasuEffect,
    "fireball": FireballEffect,
    "shadow_clone": ShadowCloneEffect,
    "chidori": ChidoriEffect,
    "hosenka": HosenkaEffect,
    "ryuka": RyukaEffect,
    "kagutsuchi": KagutsuchiEffect,
    "sharingan": SharinganEffect,
}


def _palm_norm(hand: HandData) -> tuple[float, float]:
    idxs = (0, 5, 9, 13, 17)
    cx = sum(hand.landmarks[i][0] for i in idxs) / len(idxs)
    cy = sum(hand.landmarks[i][1] for i in idxs) / len(idxs)
    return float(cx), float(cy)


class EffectManager:
    def __init__(self) -> None:
        self._active: list[BaseEffect] = []
        self._fire_pos: tuple[float, float] = (0.50, 0.55)
        self._chidori_pos: tuple[float, float] = (0.60, 0.58)
        self._eye_left: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._eye_right: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._eye_stale_sec: float = 0.0

    @property
    def needs_segmentation(self) -> bool:
        return any(e.requires_segmentation for e in self._active)

    @property
    def needs_eyes(self) -> bool:
        """Возвращает True, если хотя бы одному активному эффекту нужен трекинг глаз."""
        return any(eff.requires_eyes for eff in self._active)

    @property
    def active_count(self) -> int:
        return len(self._active)

    def clear(self) -> None:
        self._active.clear()

    def trigger(self, effect_name: str, duration_sec: float = 3.5) -> bool:
        factory = EFFECT_REGISTRY.get(effect_name)

        if factory is None:
            logger.warning("Неизвестный эффект: %s", effect_name)
            return False

        new_eff = factory(duration_sec)
        target_cls = type(new_eff)

        self._active = [
            e for e in self._active
            if not isinstance(e, target_cls)
        ]

        self._active.append(new_eff)
        return True

    def update_gpu(
        self,
        dt: float,
        hands: list[HandData],
        eyes: list[EyeData] | None = None,
    ) -> GPUShaderUniforms:
        """
        Лёгкое обновление таймеров (0% нагрузки на CPU-частицы) и плавная 120+ FPS
        экспоненциальная интерполяция координат рук и глаз для GLSL-шейдеров видеокарты.
        """
        remaining: list[BaseEffect] = []
        for eff in self._active:
            eff.elapsed += max(0.0, dt)
            if not eff.is_finished:
                remaining.append(eff)

        self._active = remaining

        if hands:
            centers = [_palm_norm(h) for h in hands]

            target_fire = (
                sum(p[0] for p in centers) / len(centers),
                sum(p[1] for p in centers) / len(centers),
            )

            primary = next(
                (h for h in hands if h.handedness == "Right"),
                hands[0]
            )

            target_chidori = _palm_norm(primary)

            k_fire = 1.0 - math.exp(-15.0 * max(0.0, dt))
            k_chidori = 1.0 - math.exp(-24.0 * max(0.0, dt))

            self._fire_pos = (
                self._fire_pos[0] +
                (target_fire[0] - self._fire_pos[0]) * k_fire,
                self._fire_pos[1] +
                (target_fire[1] - self._fire_pos[1]) * k_fire,
            )

            self._chidori_pos = (
                self._chidori_pos[0] +
                (target_chidori[0] - self._chidori_pos[0]) * k_chidori,
                self._chidori_pos[1] +
                (target_chidori[1] - self._chidori_pos[1]) * k_chidori,
            )

        if eyes:
            self._eye_stale_sec = 0.0
            k_eye = 1.0 - math.exp(-20.0 * max(0.0, dt))
            left_target = (eyes[0].x, eyes[0].y, eyes[0].radius)
            if self._eye_left[2] <= 0.001:
                self._eye_left = left_target
            else:
                self._eye_left = tuple(
                    self._eye_left[i] + (left_target[i] - self._eye_left[i]) * k_eye
                    for i in range(3)
                )  # type: ignore[assignment]

            if len(eyes) >= 2:
                right_target = (eyes[1].x, eyes[1].y, eyes[1].radius)
                if self._eye_right[2] <= 0.001:
                    self._eye_right = right_target
                else:
                    self._eye_right = tuple(
                        self._eye_right[i] + (right_target[i] - self._eye_right[i]) * k_eye
                        for i in range(3)
                    )  # type: ignore[assignment]
            else:
                self._eye_right = (0.0, 0.0, 0.0)
        else:
            self._eye_stale_sec += max(0.0, dt)
            if self._eye_stale_sec > 0.40:
                self._eye_left = (0.0, 0.0, 0.0)
                self._eye_right = (0.0, 0.0, 0.0)

        u = GPUShaderUniforms(
            fire_pos=self._fire_pos,
            chidori_pos=self._chidori_pos,
            eye_left=self._eye_left,
            eye_right=self._eye_right,
        )

        for eff in self._active:
            if isinstance(eff, AmaterasuEffect):
                fade_in = min(1.0, eff.elapsed / 0.22)
                fade_out = 1.0 if eff.progress < 0.78 else max(0.0, (1.0 - eff.progress) / 0.22)
                u.amaterasu_intensity = fade_in * fade_out
                u.amaterasu_radius = 0.08 + 0.14 * min(1.0, eff.elapsed * 1.4) * fade_out
            elif isinstance(eff, FireballEffect):
                fade_in = min(1.0, eff.elapsed / 0.22)
                fade_out = (
                    1.0 if eff.progress < 0.78
                    else max(0.0, (1.0 - eff.progress) / 0.22)
                )
                u.fire_intensity = fade_in * fade_out
                u.fire_radius = (
                    0.08 + 0.14 *
                    min(1.0, eff.elapsed * 1.4) * fade_out
                )

            elif isinstance(eff, ShadowCloneEffect):
                u.clone_active = 1.0
                fade_in = min(1.0, eff.elapsed / 0.25)
                fade_out = min(
                    1.0,
                    max(0.0, (eff.duration_sec - eff.elapsed) / 0.35)
                )
                u.clone_vis = fade_in * fade_out

                spawn_smoke = max(0.0, 1.0 - eff.elapsed / 0.65)
                despawn_smoke = max(
                    0.0,
                    1.0 - max(
                        0.0,
                        (eff.duration_sec - eff.elapsed)
                    ) / 0.60
                )
                u.clone_smoke = max(spawn_smoke, despawn_smoke)

            elif isinstance(eff, ChidoriEffect):
                fade_in = min(1.0, eff.elapsed / 0.15)
                fade_out = (
                    1.0 if eff.progress < 0.84
                    else max(0.0, (1.0 - eff.progress) / 0.16)
                )
                u.chidori_intensity = fade_in * fade_out
            elif isinstance(eff, SharinganEffect):
                fade_in = min(1.0, eff.elapsed / 0.25)
                fade_out = 1.0 if eff.progress < 0.85 else max(0.0, (1.0 - eff.progress) / 0.15)
                u.sharingan_intensity = fade_in * fade_out

        return u

    def update(self, dt: float, ctx: EffectContext) -> None:
        remaining = []

        for eff in self._active:
            eff.update(dt, ctx)

            if not eff.is_finished:
                remaining.append(eff)

        self._active = remaining

    def draw(
        self,
        frame_bgr: np.ndarray,
        ctx: EffectContext
    ) -> np.ndarray:

        out = frame_bgr

        for eff in self._active:
            out = eff.draw(out, ctx)

        return out
