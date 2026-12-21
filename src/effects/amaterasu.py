"""Эффект Аматэрасу — чёрное пламя с багровыми искрами."""

from __future__ import annotations

import numpy as np

from src.effects.base_effect import EffectContext
from src.effects.fireball import FireballEffect


class AmaterasuEffect(FireballEffect):
    """Использует динамику огненного шара, но рисует пламя почти чёрным."""

    def draw(self, frame_bgr: np.ndarray, ctx: EffectContext) -> np.ndarray:
        out = self._flames.draw_alpha(
            frame_bgr,
            color_bgr=(5, 2, 10),
            max_alpha=0.92,
        )
        return self._sparks.draw_additive(
            out,
            color_fn=lambda t: (
                int(18 * (1.0 - t)),
                int(5 * (1.0 - t)),
                int(75 * (1.0 - t)),
            ),
            shrink=True,
            blur_ksize=9,
        )
