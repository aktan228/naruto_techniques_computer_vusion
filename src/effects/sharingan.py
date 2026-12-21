"""Эффект Шарингана клана Учиха: алая радужка с тремя вращающимися томоэ (CPU fallback + метаданные GPU)."""

from __future__ import annotations

import math

import cv2
import numpy as np

from src.effects.base_effect import BaseEffect, EffectContext
from src.vision.eye_tracker import EyeData


class SharinganEffect(BaseEffect):
    """Отображает красные глаза Шаринган с тремя томоэ поверх глаз пользователя."""

    requires_eyes: bool = True

    def __init__(self, duration_sec: float = 5.0) -> None:
        super().__init__(duration_sec=duration_sec)
        self._smoothed_eyes: list[EyeData] = []
        self._stale_sec: float = 0.0

    def update(self, dt: float, ctx: EffectContext) -> None:
        super().update(dt, ctx)
        if ctx.eyes:
            self._stale_sec = 0.0
            if len(self._smoothed_eyes) != len(ctx.eyes):
                self._smoothed_eyes = [EyeData(e.x, e.y, e.radius) for e in ctx.eyes]
            else:
                k = 1.0 - math.exp(-18.0 * max(0.0, dt))
                for prev, cur in zip(self._smoothed_eyes, ctx.eyes):
                    prev.x += (cur.x - prev.x) * k
                    prev.y += (cur.y - prev.y) * k
                    prev.radius += (cur.radius - prev.radius) * k
        else:
            self._stale_sec += max(0.0, dt)
            if self._stale_sec > 0.40:
                self._smoothed_eyes.clear()

    def _intensity(self) -> float:
        fade_in = min(1.0, self.elapsed / 0.25)
        fade_out = 1.0 if self.progress < 0.85 else max(0.0, (1.0 - self.progress) / 0.15)
        return fade_in * fade_out

    def draw(self, frame_bgr: np.ndarray, ctx: EffectContext) -> np.ndarray:
        intensity = self._intensity()
        if intensity <= 0.01 or not self._smoothed_eyes:
            return frame_bgr

        h, w = frame_bgr.shape[:2]
        out = frame_bgr.copy()
        rot_angle = self.elapsed * 2.4

        for eye in self._smoothed_eyes:
            cx = int(eye.x * w)
            cy = int(eye.y * h)
            r = max(8, int(eye.radius * h))

            pad = int(r * 2.2)
            x0, x1 = max(0, cx - pad), min(w, cx + pad + 1)
            y0, y1 = max(0, cy - pad), min(h, cy + pad + 1)
            if x1 <= x0 or y1 <= y0:
                continue

            roi = out[y0:y1, x0:x1].astype(np.float32)
            overlay = roi.copy()
            lx, ly = cx - x0, cy - y0

            # Мягкое алое свечение вокруг глаза
            cv2.circle(overlay, (lx, ly), int(r * 1.45), (18, 12, 165), -1, cv2.LINE_AA)
            roi = cv2.addWeighted(overlay, 0.22 * intensity, roi, 1.0 - 0.22 * intensity, 0.0)

            eye_layer = roi.copy()
            # Алая радужка + тёмный лимб по краю
            cv2.circle(eye_layer, (lx, ly), r, (14, 16, 225), -1, cv2.LINE_AA)
            cv2.circle(eye_layer, (lx, ly), r, (10, 6, 45), max(1, r // 7), cv2.LINE_AA)
            # Внутреннее кольцо орбиты томоэ
            orbit_r = max(3, int(r * 0.56))
            cv2.circle(eye_layer, (lx, ly), orbit_r, (12, 8, 35), max(1, r // 12), cv2.LINE_AA)
            # Чёрный зрачок в центре
            cv2.circle(eye_layer, (lx, ly), max(2, int(r * 0.24)), (8, 6, 12), -1, cv2.LINE_AA)

            # 3 вращающихся томоэ
            tomoe_r = max(2, int(r * 0.14))
            for i in range(3):
                ang = rot_angle + i * (2.0 * math.pi / 3.0)
                tx = int(lx + math.cos(ang) * orbit_r)
                ty = int(ly + math.sin(ang) * orbit_r)
                cv2.circle(eye_layer, (tx, ty), tomoe_r, (8, 6, 12), -1, cv2.LINE_AA)
                # Небольшой «хвостик» запятой томоэ по касательной
                tail_ang = ang - 0.48
                tail_x = int(lx + math.cos(tail_ang) * (orbit_r * 0.96))
                tail_y = int(ly + math.sin(tail_ang) * (orbit_r * 0.96))
                cv2.line(eye_layer, (tx, ty), (tail_x, tail_y), (8, 6, 12), max(1, tomoe_r), cv2.LINE_AA)

            # Мягкая круглая маска, чтобы границы глаза выглядели естественно
            yy, xx = np.ogrid[y0:y1, x0:x1]
            dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            mask = np.clip((r * 1.05 - dist) / max(2.0, r * 0.25), 0.0, 1.0) * (0.86 * intensity)
            mask3 = mask[:, :, None]

            blended = eye_layer * mask3 + roi * (1.0 - mask3)
            out[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)

        return out
