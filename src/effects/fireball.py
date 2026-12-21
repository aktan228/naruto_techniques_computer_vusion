"""Эффект Katon: Goukakyuu no Jutsu (Огненный шар)."""

from __future__ import annotations

import math

import cv2
import numpy as np

from src.effects.base_effect import BaseEffect, EffectContext
from src.effects.particles import ParticleSystem


def _fire_color_bgr(t: float) -> tuple[int, int, int]:
    """Градиент температуры пламени по времени жизни частицы t in [0..1] (BGR)."""
    if t < 0.20:
        # Бело-жёлтое ядро
        k = t / 0.20
        return (int(210 * (1.0 - k) + 60 * k), 250, 255)
    if t < 0.55:
        # Ярко-жёлтый -> насыщенный оранжевый
        k = (t - 0.20) / 0.35
        return (int(60 * (1.0 - k) + 15 * k), int(240 * (1.0 - k) + 115 * k), 255)
    # Оранжевый -> тёмно-алый угасающий край
    k = (t - 0.55) / 0.45
    fade = max(0.0, 1.0 - 0.75 * k)
    return (int(12 * fade), int(110 * (1.0 - k) * fade), int(235 * fade))


class FireballEffect(BaseEffect):
    """Объёмный поток пламени и растущий огненный шар от рук / верхней части кадра."""

    def __init__(self, duration_sec: float = 3.2) -> None:
        super().__init__(duration_sec=duration_sec)
        self._flames = ParticleSystem(max_particles=280, drag=0.96, gravity_y=-190.0)
        self._sparks = ParticleSystem(max_particles=90, drag=0.98, gravity_y=-95.0)
        self._anchor: tuple[float, float] | None = None

    def update(self, dt: float, ctx: EffectContext) -> None:
        super().update(dt, ctx)
        target = ctx.hands_center_px()
        if target is None:
            target = (ctx.frame_width // 2, int(ctx.frame_height * 0.55))

        if self._anchor is None:
            self._anchor = (float(target[0]), float(target[1]))
        else:
            lerp = min(1.0, dt * 10.0)
            self._anchor = (
                self._anchor[0] + (target[0] - self._anchor[0]) * lerp,
                self._anchor[1] + (target[1] - self._anchor[1]) * lerp,
            )

        # Интенсивность спавна плавно затухает к концу техники
        envelope = 1.0 if self.progress < 0.78 else max(0.0, (1.0 - self.progress) / 0.22)
        spawn_count = int(14 * envelope)
        ax, ay = self._anchor

        # Радиус огненного шара пульсирует и расширяется
        orb_radius = 28.0 + 46.0 * min(1.0, self.elapsed * 1.6) * envelope

        for _ in range(spawn_count):
            angle = float(np.random.uniform(0.0, 2.0 * math.pi))
            dist = float(np.random.uniform(0.0, orb_radius * 0.65))
            sx = ax + math.cos(angle) * dist
            sy = ay + math.sin(angle) * dist

            vx = math.cos(angle) * float(np.random.uniform(35.0, 145.0)) + float(
                np.random.uniform(-35.0, 35.0)
            )
            vy = math.sin(angle) * float(np.random.uniform(25.0, 115.0)) - float(
                np.random.uniform(45.0, 140.0)
            )
            radius = float(np.random.uniform(16.0, 38.0)) * (0.65 + 0.45 * envelope)
            lifetime = float(np.random.uniform(0.32, 0.72))
            self._flames.spawn(sx, sy, vx, vy, radius, lifetime)

        # Яркие искры вокруг шара
        for _ in range(int(4 * envelope)):
            angle = float(np.random.uniform(0.0, 2.0 * math.pi))
            speed = float(np.random.uniform(130.0, 290.0))
            self._sparks.spawn(
                ax,
                ay,
                math.cos(angle) * speed,
                math.sin(angle) * speed - 60.0,
                radius=float(np.random.uniform(3.0, 6.0)),
                lifetime=float(np.random.uniform(0.25, 0.55)),
            )

        self._flames.update(dt, turbulence=160.0)
        self._sparks.update(dt, turbulence=90.0)

    def draw(self, frame_bgr: np.ndarray, ctx: EffectContext) -> np.ndarray:
        out = self._flames.draw_additive(frame_bgr, color_fn=_fire_color_bgr, shrink=True, blur_ksize=25)
        out = self._sparks.draw_additive(
            out,
            color_fn=lambda t: (int(120 * (1.0 - t)), int(235 * (1.0 - 0.5 * t)), 255),
            shrink=True,
            blur_ksize=7,
        )

        # Яркое пульсирующее ядро огненного шара
        if self._anchor is not None and self.progress < 0.88:
            envelope = 1.0 if self.progress < 0.72 else max(0.0, (0.88 - self.progress) / 0.16)
            pulse = 1.0 + 0.12 * math.sin(self.elapsed * 22.0)
            core_r = max(6, int(34 * envelope * pulse))
            cx, cy = int(self._anchor[0]), int(self._anchor[1])

            core_layer = np.zeros_like(out)
            cv2.circle(core_layer, (cx, cy), int(core_r * 1.8), (15, 95, 235), -1, cv2.LINE_AA)
            cv2.circle(core_layer, (cx, cy), core_r, (90, 220, 255), -1, cv2.LINE_AA)
            cv2.circle(core_layer, (cx, cy), max(3, core_r // 2), (210, 250, 255), -1, cv2.LINE_AA)
            core_layer = cv2.GaussianBlur(core_layer, (31, 31), 0)
            out = cv2.add(out, core_layer)

        return out
