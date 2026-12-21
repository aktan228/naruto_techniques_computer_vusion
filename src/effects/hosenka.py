import random

import cv2

from src.effects.base_effect import BaseEffect, EffectContext
from src.effects.particles import ParticleSystem, draw_fireball


class HosenkaEffect(BaseEffect):
    def __init__(self, duration_sec: float = 5.0):
        super().__init__(duration_sec)
        self.balls = []
        self.particles = ParticleSystem()
        self.spawn_timer = 0.0
        self.spawn_interval = 0.25
        self.max_balls = 9
        self.x = 0
        self.y = 0

    def update(self, dt: float, ctx: EffectContext) -> None:
        super().update(dt, ctx)

        center = ctx.primary_hand_px()
        if center:
            self.x, self.y = center

        self.spawn_timer += dt

        if self.elapsed < 2.5 and self.spawn_timer >= self.spawn_interval:
            self.spawn_timer = 0
            if len(self.balls) < self.max_balls and center:
                angle = random.uniform(-0.9, 0.9)
                speed = random.uniform(300, 480)
                self.balls.append({
                    "x": float(self.x),
                    "y": float(self.y),
                    "vx": speed * __import__("math").sin(angle),
                    "vy": -speed * __import__("math").cos(angle),
                    "radius": random.randint(13, 23),
                    "life": 1.5,
                })

        for ball in self.balls:
            ball["x"] += ball["vx"] * dt
            ball["y"] += ball["vy"] * dt
            ball["vy"] += 40 * dt
            ball["life"] -= dt

            if random.random() < 0.3:
                self.particles.emit(
                    ball["x"], ball["y"],
                    count=2, color=(0, 140, 255),
                    speed=40, life=0.3, radius=4,
                )

        self.balls = [b for b in self.balls if b["life"] > 0]
        self.particles.update(dt)

    def draw(self, frame_bgr, ctx):
        for ball in self.balls:
            draw_fireball(frame_bgr, ball["x"], ball["y"], ball["radius"])

        self.particles.draw(frame_bgr)
        return frame_bgr