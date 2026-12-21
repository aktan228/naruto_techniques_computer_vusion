"""Лёгкая система 2D-частиц с аддитивным свечением для огня, искр и дыма."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np


@dataclass
class Particle:
    """Одна частица эффекта."""

    x: float
    y: float
    vx: float
    vy: float
    radius: float
    age: float
    lifetime: float
    seed: float = 0.0


ColorFn = Callable[[float], tuple[int, int, int]]


class ParticleSystem:
    """Управляет списком частиц и рендерит их с мягким свечением."""

    def __init__(self, max_particles: int = 260, drag: float = 0.98, gravity_y: float = 0.0) -> None:
        self.max_particles = max_particles
        self.drag = drag
        self.gravity_y = gravity_y
        self.particles: list[Particle] = []

    def spawn(
        self,
        x: float,
        y: float,
        vx: float,
        vy: float,
        radius: float,
        lifetime: float,
    ) -> None:
        """Добавляет новую частицу, если не превышен лимит."""
        if len(self.particles) >= self.max_particles:
            return
        self.particles.append(
            Particle(
                x=float(x),
                y=float(y),
                vx=float(vx),
                vy=float(vy),
                radius=max(1.5, float(radius)),
                age=0.0,
                lifetime=max(0.05, float(lifetime)),
                seed=float(np.random.uniform(0.0, 6.28)),
            )
        )

    def update(self, dt: float, turbulence: float = 0.0) -> None:
        """Обновляет координаты, скорости и удаляет погасшие частицы."""
        alive: list[Particle] = []
        damp = self.drag ** max(1.0, dt * 60.0)
        for p in self.particles:
            p.age += dt
            if p.age >= p.lifetime:
                continue
            if turbulence > 0.0:
                p.vx += float(np.sin(p.age * 11.0 + p.seed)) * turbulence * dt
            p.vy += self.gravity_y * dt
            p.vx *= damp
            p.vy *= damp
            p.x += p.vx * dt
            p.y += p.vy * dt
            alive.append(p)
        self.particles = alive

    def draw_additive(
        self,
        frame_bgr: np.ndarray,
        color_fn: ColorFn,
        shrink: bool = True,
        blur_ksize: int = 21,
    ) -> np.ndarray:
        """
        Рендерит частицы на уменьшенном буфере со свечением (GaussianBlur)
        и складывает с кадром через cv2.add (эффект пламени / энергии).
        """
        if not self.particles:
            return frame_bgr

        h, w = frame_bgr.shape[:2]
        scale = 0.5
        sh, sw = max(1, int(h * scale)), max(1, int(w * scale))
        glow = np.zeros((sh, sw, 3), dtype=np.uint8)

        for p in self.particles:
            t = min(1.0, max(0.0, p.age / p.lifetime))
            radius_factor = (1.0 - 0.72 * t) if shrink else (0.7 + 0.8 * t)
            r = max(1, int(p.radius * radius_factor * scale))
            cx, cy = int(p.x * scale), int(p.y * scale)
            if cx < -r or cx >= sw + r or cy < -r or cy >= sh + r:
                continue
            color = color_fn(t)
            cv2.circle(glow, (cx, cy), r, color, -1, lineType=cv2.LINE_AA)

        k = max(3, blur_ksize // 2)
        if k % 2 == 0:
            k += 1
        glow = cv2.GaussianBlur(glow, (k, k), 0)
        glow_full = cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.add(frame_bgr, glow_full)

    def draw_alpha(
        self,
        frame_bgr: np.ndarray,
        color_bgr: tuple[int, int, int] = (235, 235, 240),
        max_alpha: float = 0.55,
    ) -> np.ndarray:
        """Рендерит полупрозрачные облака (например, дым появления клонов)."""
        if not self.particles:
            return frame_bgr

        h, w = frame_bgr.shape[:2]
        overlay = frame_bgr.copy()
        alpha_mask = np.zeros((h, w), dtype=np.float32)

        for p in self.particles:
            t = min(1.0, max(0.0, p.age / p.lifetime))
            r = max(2, int(p.radius * (0.65 + 0.85 * t)))
            cx, cy = int(p.x), int(p.y)
            if cx < -r or cx >= w + r or cy < -r or cy >= h + r:
                continue
            a = float(max_alpha * (1.0 - t) ** 1.3)
            cv2.circle(overlay, (cx, cy), r, color_bgr, -1, lineType=cv2.LINE_AA)
            cv2.circle(alpha_mask, (cx, cy), r, a, -1, lineType=cv2.LINE_AA)

        alpha_mask = cv2.GaussianBlur(alpha_mask, (25, 25), 0)[..., None]
        blended = frame_bgr.astype(np.float32) * (1.0 - alpha_mask) + overlay.astype(np.float32) * alpha_mask
        return np.clip(blended, 0, 255).astype(np.uint8)
