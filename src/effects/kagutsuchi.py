import random

import cv2
import numpy as np

from src.effects.base_effect import BaseEffect, EffectContext
from src.effects.particles import ParticleSystem, draw_glow


class KagutsuchiEffect(BaseEffect):
    def __init__(self, duration_sec: float = 6.0):
        super().__init__(duration_sec)
        self.particles = ParticleSystem()
        self.x = 0
        self.y = 0
        self.mode = "flames"

    def update(self, dt: float, ctx: EffectContext) -> None:
        super().update(dt, ctx)

        center = ctx.primary_hand_px()
        if center:
            self.x, self.y = center

        if self.elapsed < self.duration_sec and center:
            for _ in range(8):
                self.particles.emit(
                    self.x + random.randint(-45, 45),
                    self.y + random.randint(-35, 35),
                    count=1,
                    color=(15, 10, 20),
                    speed=65,
                    life=0.7,
                    radius=random.randint(7, 16),
                )

        self.particles.update(dt)

    def draw(self, frame_bgr, ctx):
        if self.x and self.y:
            overlay = frame_bgr.copy()

            if self.mode == "flames":
                for _ in range(7):
                    ox = random.randint(-45, 45)
                    height = random.randint(40, 100)
                    points = np.array([
                        [self.x + ox - 14, self.y],
                        [self.x + ox - 20, self.y - height // 2],
                        [self.x + ox, self.y - height],
                        [self.x + ox + 12, self.y - height // 2],
                        [self.x + ox + 15, self.y],
                    ], dtype=np.int32)

                    cv2.fillPoly(overlay, [points], (5, 5, 12))
                    cv2.polylines(
                        overlay, [points], True,
                        (65, 25, 100), 2, cv2.LINE_AA,
                    )

                draw_glow(overlay, self.x, self.y - 35, 55, (50, 0, 90), 0.25)

            elif self.mode == "blade":
                points = np.array([
                    [self.x - 12, self.y + 80],
                    [self.x + 12, self.y + 80],
                    [self.x + 8, self.y - 100],
                    [self.x, self.y - 150],
                    [self.x - 8, self.y - 100],
                ], dtype=np.int32)

                cv2.fillPoly(overlay, [points], (5, 5, 12))
                cv2.polylines(
                    overlay, [points], True,
                    (100, 30, 160), 3, cv2.LINE_AA,
                )

            elif self.mode == "shield":
                cv2.ellipse(
                    overlay, (self.x, self.y), (75, 100),
                    0, 0, 360, (5, 5, 12), 12, cv2.LINE_AA,
                )
                cv2.ellipse(
                    overlay, (self.x, self.y), (75, 100),
                    0, 0, 360, (90, 20, 140), 3, cv2.LINE_AA,
                )

            cv2.addWeighted(overlay, 0.85, frame_bgr, 0.15, 0, frame_bgr)

        self.particles.draw(frame_bgr)
        return frame_bgr