
import cv2
import numpy as np
import random
import math


class Particle:
    def __init__(self, x, y, color, speed=100, life=1.0, radius=8):
        self.x = float(x)
        self.y = float(y)

        angle = random.uniform(0, math.pi * 2)
        velocity = random.uniform(speed * 0.3, speed)

        self.vx = math.cos(angle) * velocity
        self.vy = math.sin(angle) * velocity

        self.color = color
        self.life = life
        self.max_life = life
        self.radius = radius

    def update(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt

        self.vy -= 35 * dt
        self.life -= dt

    def draw(self, frame):
        if self.life <= 0:
            return

        ratio = self.life / self.max_life
        radius = max(1, int(self.radius * ratio))

        cv2.circle(
            frame,
            (int(self.x), int(self.y)),
            radius,
            self.color,
            -1,
            cv2.LINE_AA
        )


class ParticleSystem:
    def __init__(self):
        self.particles = []

    def emit(self, x, y, count=10, color=(0, 140, 255),
             speed=100, life=0.7, radius=8):
        for _ in range(count):
            self.particles.append(
                Particle(
                    x, y,
                    color,
                    speed=speed,
                    life=life,
                    radius=radius
                )
            )

    def update(self, dt):
        for particle in self.particles:
            particle.update(dt)

        self.particles = [
            p for p in self.particles if p.life > 0
        ]

    def draw(self, frame):
        for particle in self.particles:
            particle.draw(frame)


def draw_glow(frame, x, y, radius, color, intensity=0.5):
    overlay = frame.copy()

    cv2.circle(
        overlay,
        (int(x), int(y)),
        int(radius),
        color,
        -1,
        cv2.LINE_AA
    )

    cv2.addWeighted(
        overlay,
        intensity,
        frame,
        1 - intensity,
        0,
        frame
    )


def draw_fireball(frame, x, y, radius):
    draw_glow(frame, x, y, radius * 1.8, (0, 80, 255), 0.18)
    draw_glow(frame, x, y, radius, (0, 180, 255), 0.45)

    cv2.circle(
        frame, (int(x), int(y)),
        int(radius * 0.65),
        (0, 220, 255), -1, cv2.LINE_AA
    )

    cv2.circle(
        frame, (int(x), int(y)),
        int(radius * 0.3),
        (180, 245, 255), -1, cv2.LINE_AA
    )
