"""Эффект Chidori (Тысяча птиц) — ветвящиеся молнии, привязанные к ладони."""

from __future__ import annotations

import math

import cv2
import numpy as np

from src.effects.base_effect import BaseEffect, EffectContext
from src.effects.particles import ParticleSystem


class ChidoriEffect(BaseEffect):
    """Генерирует электрическое ядро и процедурные разряды молний вокруг ведущей руки."""

    def __init__(self, duration_sec: float = 3.8) -> None:
        super().__init__(duration_sec=duration_sec)
        self._sparks = ParticleSystem(max_particles=110, drag=0.95, gravity_y=120.0)
        self._anchor: tuple[float, float] | None = None

    def update(self, dt: float, ctx: EffectContext) -> None:
        super().update(dt, ctx)
        target = ctx.primary_hand_px()
        if target is None:
            target = (int(ctx.frame_width * 0.60), int(ctx.frame_height * 0.58))

        if self._anchor is None:
            self._anchor = (float(target[0]), float(target[1]))
        else:
            lerp = min(1.0, dt * 16.0)
            self._anchor = (
                self._anchor[0] + (target[0] - self._anchor[0]) * lerp,
                self._anchor[1] + (target[1] - self._anchor[1]) * lerp,
            )

        envelope = 1.0 if self.progress < 0.85 else max(0.0, (1.0 - self.progress) / 0.15)
        ax, ay = self._anchor
        for _ in range(int(6 * envelope)):
            ang = float(np.random.uniform(0.0, 2.0 * math.pi))
            spd = float(np.random.uniform(140.0, 340.0))
            self._sparks.spawn(
                ax,
                ay,
                math.cos(ang) * spd,
                math.sin(ang) * spd,
                radius=float(np.random.uniform(2.5, 5.5)),
                lifetime=float(np.random.uniform(0.16, 0.38)),
            )
        self._sparks.update(dt)

    def draw(self, frame_bgr: np.ndarray, ctx: EffectContext) -> np.ndarray:
        if self._anchor is None:
            return frame_bgr

        envelope = 1.0 if self.progress < 0.85 else max(0.0, (1.0 - self.progress) / 0.15)
        cx, cy = int(self._anchor[0]), int(self._anchor[1])

        glow_layer = np.zeros_like(frame_bgr)
        sharp_layer = np.zeros_like(frame_bgr)

        # Пульсирующее электрическое ядро в ладони (BGR: голубой + белый)
        pulse = 1.0 + 0.22 * math.sin(self.elapsed * 34.0)
        core_r = max(6, int(28 * envelope * pulse))
        cv2.circle(glow_layer, (cx, cy), int(core_r * 2.5), (245, 140, 20), -1, cv2.LINE_AA)
        cv2.circle(glow_layer, (cx, cy), int(core_r * 1.4), (255, 225, 110), -1, cv2.LINE_AA)
        cv2.circle(sharp_layer, (cx, cy), max(4, int(core_r * 0.65)), (255, 252, 235), -1, cv2.LINE_AA)

        # Ветвящиеся разряды молний вокруг руки
        num_bolts = max(3, int(12 * envelope))
        max_len = 85.0 + 55.0 * envelope
        for _ in range(num_bolts):
            ang = float(np.random.uniform(0.0, 2.0 * math.pi))
            length = float(np.random.uniform(max_len * 0.45, max_len))
            ex = cx + int(math.cos(ang) * length)
            ey = cy + int(math.sin(ang) * length)
            self._draw_bolt(glow_layer, sharp_layer, (cx, cy), (ex, ey), depth=3, thickness=2)

        glow_blur = cv2.GaussianBlur(glow_layer, (25, 25), 0)
        out = cv2.add(frame_bgr, glow_blur)
        out = cv2.add(out, sharp_layer)
        out = self._sparks.draw_additive(
            out,
            color_fn=lambda t: (255, int(235 * (1.0 - 0.5 * t)), int(180 * (1.0 - t))),
            shrink=True,
            blur_ksize=5,
        )
        return out

    def _draw_bolt(
        self,
        glow_layer: np.ndarray,
        sharp_layer: np.ndarray,
        p1: tuple[int, int],
        p2: tuple[int, int],
        depth: int,
        thickness: int,
    ) -> None:
        """Рекурсивно строит ломаную дугу молнии методом смещения середины отрезка."""
        pts = [p1, p2]
        spread = float(math.hypot(p2[0] - p1[0], p2[1] - p1[1])) * 0.26
        for _ in range(depth):
            next_pts: list[tuple[int, int]] = [pts[0]]
            for a, b in zip(pts[:-1], pts[1:]):
                mx = int((a[0] + b[0]) * 0.5 + np.random.uniform(-spread, spread))
                my = int((a[1] + b[1]) * 0.5 + np.random.uniform(-spread, spread))
                next_pts.append((mx, my))
                next_pts.append(b)
            pts = next_pts
            spread *= 0.52

        poly = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(glow_layer, [poly], False, (255, 175, 45), thickness + 3, cv2.LINE_AA)
        cv2.polylines(sharp_layer, [poly], False, (255, 250, 225), max(1, thickness), cv2.LINE_AA)

        # Случайное ответвление от середины дуги
        if depth >= 2 and len(pts) >= 4 and np.random.random() < 0.55:
            mid = pts[len(pts) // 2]
            ang = float(np.random.uniform(0.0, 2.0 * math.pi))
            blen = float(np.random.uniform(22.0, 52.0))
            branch_end = (mid[0] + int(math.cos(ang) * blen), mid[1] + int(math.sin(ang) * blen))
            self._draw_bolt(glow_layer, sharp_layer, mid, branch_end, depth=1, thickness=1)
