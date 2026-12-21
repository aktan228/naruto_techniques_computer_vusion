"""Эффект Kage Bunshin no Jutsu (Теневое клонирование) с сегментацией силуэта и дымом."""

from __future__ import annotations

import math

import cv2
import numpy as np

from src.effects.base_effect import BaseEffect, EffectContext
from src.effects.particles import ParticleSystem


class ShadowCloneEffect(BaseEffect):
    """Вырезает пользователя из фона и размещает теневых клонов по бокам с облаками дыма."""

    requires_segmentation: bool = True

    def __init__(self, duration_sec: float = 4.5) -> None:
        super().__init__(duration_sec=duration_sec)
        self._smoke = ParticleSystem(max_particles=180, drag=0.94, gravity_y=-35.0)
        self._spawn_poof_done = False
        self._despawn_poof_done = False

        # Конфигурация клонов: (относительный сдвиг по X, масштаб, прозрачность)
        # Сначала дальние клоны, затем ближние, поверх всех — сам пользователь
        self._clone_specs = (
            (-0.34, 0.80, 0.82),
            (0.34, 0.80, 0.82),
            (-0.19, 0.90, 0.92),
            (0.19, 0.90, 0.92),
        )

    def _emit_smoke_burst(self, width: int, height: int) -> None:
        base_y = int(height * 0.56)
        for dx_ratio, _, _ in self._clone_specs:
            cx = int(width * (0.5 + dx_ratio))
            for _ in range(18):
                ang = float(np.random.uniform(0.0, 2.0 * math.pi))
                spd = float(np.random.uniform(30.0, 165.0))
                ox = float(np.random.uniform(-35.0, 35.0))
                oy = float(np.random.uniform(-80.0, 80.0))
                self._smoke.spawn(
                    cx + ox,
                    base_y + oy,
                    math.cos(ang) * spd,
                    math.sin(ang) * spd - 25.0,
                    radius=float(np.random.uniform(22.0, 46.0)),
                    lifetime=float(np.random.uniform(0.45, 0.85)),
                )

    def update(self, dt: float, ctx: EffectContext) -> None:
        super().update(dt, ctx)
        if not self._spawn_poof_done:
            self._emit_smoke_burst(ctx.frame_width, ctx.frame_height)
            self._spawn_poof_done = True

        if not self._despawn_poof_done and (self.duration_sec - self.elapsed) <= 0.55:
            self._emit_smoke_burst(ctx.frame_width, ctx.frame_height)
            self._despawn_poof_done = True

        self._smoke.update(dt, turbulence=40.0)

    def draw(self, frame_bgr: np.ndarray, ctx: EffectContext) -> np.ndarray:
        mask = ctx.person_mask
        if mask is None:
            return self._smoke.draw_alpha(frame_bgr)

        h, w = frame_bgr.shape[:2]
        # Плавное появление и исчезновение клонов
        fade_in = min(1.0, self.elapsed / 0.25)
        fade_out = min(1.0, max(0.0, (self.duration_sec - self.elapsed) / 0.35))
        visibility = fade_in * fade_out

        canvas = frame_bgr.astype(np.float32)
        person_f = frame_bgr.astype(np.float32)

        # Лёгкое покачивание клонов для «живости»
        bob_px = int(4.0 * math.sin(self.elapsed * 3.5))

        for idx, (dx_ratio, scale, base_opacity) in enumerate(self._clone_specs):
            shift_x = int(w * dx_ratio)
            shift_y = bob_px * (1 if idx % 2 == 0 else -1)
            cloned_img, cloned_mask = self._transform_person(
                person_f, mask, scale=scale, shift_x=shift_x, shift_y=shift_y
            )
            alpha = (cloned_mask * (base_opacity * visibility))[..., None]
            canvas = canvas * (1.0 - alpha) + cloned_img * alpha

        # Настоящий пользователь рендерится на переднем плане поверх клонов
        fg_alpha = mask[..., None]
        canvas = canvas * (1.0 - fg_alpha) + person_f * fg_alpha

        result = np.clip(canvas, 0, 255).astype(np.uint8)
        return self._smoke.draw_alpha(result, color_bgr=(242, 242, 246), max_alpha=0.68)

    @staticmethod
    def _transform_person(
        person_f: np.ndarray,
        mask: np.ndarray,
        scale: float,
        shift_x: int,
        shift_y: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Масштабирует силуэт относительно нижнего центра кадра и сдвигает по X/Y."""
        h, w = mask.shape[:2]
        cx = w * 0.5
        cy = h * 0.92  # привязка к нижней границе, чтобы клоны стояли в кадре естественно
        matrix = np.array(
            [
                [scale, 0.0, (1.0 - scale) * cx + shift_x],
                [0.0, scale, (1.0 - scale) * cy + shift_y],
            ],
            dtype=np.float32,
        )
        warped_img = cv2.warpAffine(
            person_f,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        warped_mask = cv2.warpAffine(
            mask,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        return warped_img, warped_mask
