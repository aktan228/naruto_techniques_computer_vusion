import math
import random

import cv2

from src.effects.base_effect import BaseEffect, EffectContext
from src.effects.particles import ParticleSystem


class RyukaEffect(BaseEffect):
    def __init__(self, duration_sec: float = 5.0):
        super().__init__(duration_sec)
        self.particles = ParticleSystem()
        self.x = 0
        self.y = 0
        self.angle = -math.pi / 2

    def update(self, dt: float, ctx: EffectContext) -> None:
        super().update(dt, ctx)

        center = ctx.primary_hand_px()
        if center:
            self.x, self.y = center

        if self.elapsed < self.duration_sec:
            for _ in range(12):
                distance = random.uniform(20, 220)
                spread = random.uniform(-0.3, 0.3)

                px = self.x + math.cos(self.angle + spread) * distance
                py = self.y + math.sin(self.angle + spread) * distance

                self.particles.emit(
                    px, py, count=1,
                    color=(0, 150, 255),
                    speed=90, life=0.5,
                    radius=random.randint(5, 11),
                )

        self.particles.update(dt)

    def draw(self, frame_bgr, ctx):
        if self.x and self.y:
            end_x = int(self.x + math.cos(self.angle) * 320)
            end_y = int(self.y + math.sin(self.angle) * 320)

            overlay = frame_bgr.copy()

            cv2.line(overlay, (self.x, self.y), (end_x, end_y),
                     (0, 80, 255), 65, cv2.LINE_AA)
            cv2.line(overlay, (self.x, self.y), (end_x, end_y),
                     (0, 180, 255), 35, cv2.LINE_AA)
            cv2.line(overlay, (self.x, self.y), (end_x, end_y),
                     (120, 235, 255), 12, cv2.LINE_AA)

            cv2.addWeighted(overlay, 0.45, frame_bgr, 0.55, 0, frame_bgr)

        self.particles.draw(frame_bgr)
        return frame_bgr