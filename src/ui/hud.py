"""HUD-интерфейс (поддерживает рендер в прозрачную GPU BGRA-текстуру с троттлингом обновления)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np

from src.recognition.jutsu_matcher import JutsuDefinition, TrainingHint
from src.recognition.seal_classifier import SealClassifier
from src.recognition.smoother import SmootherOutput
from src.ui.overlay import draw_panel, draw_progress_bar, overlay_bgra, put_text_utf8
from src.utils.config import resolve_path
from src.vision.hand_tracker import HandData

_HAND_CONNECTIONS = list(mp.solutions.hands.HAND_CONNECTIONS)


@dataclass
class HUDState:
    """Срез состояния приложения для отрисовки интерфейса."""

    fps: float
    cv_fps: float
    gpu_name: str
    smoother: SmootherOutput
    prediction_source: str
    buffer: list[str]
    buffer_time_left: float
    buffer_timeout: float
    training_mode: bool
    training_hint: TrainingHint | None
    easy_mode: bool
    debug_skeleton: bool
    sound_enabled: bool
    hands: list[HandData] | None = None


class HUD:
    """Отрисовывает панели интерфейса на BGR-кадре или в прозрачный BGRA-слой для GPU."""

    def __init__(
        self,
        classifier: SealClassifier,
        seals_icons_dir: str | Path = "assets/images/seals",
        banner_duration_sec: float = 2.4,
        show_fps: bool = True,
        gpu_hud_refresh_hz: float = 30.0,
    ) -> None:
        self.classifier = classifier
        self.seals_icons_dir = resolve_path(seals_icons_dir)
        self.banner_duration_sec = max(0.8, float(banner_duration_sec))
        self.show_fps = show_fps
        self._refresh_interval = 1.0 / max(10.0, float(gpu_hud_refresh_hz))

        self._icons: dict[str, np.ndarray] = {}
        self._seal_previews: dict[str, np.ndarray] = {}
        self._load_seal_icons()

        self._active_banner_jutsu: JutsuDefinition | None = None
        self._banner_sequence: list[str] = []
        self._banner_until: float = 0.0

        self._bgra_buffer: np.ndarray | None = None
        self._last_hud_render_ts: float = 0.0
        self._force_dirty: bool = True

    def _load_seal_icons(self) -> None:
        if not self.seals_icons_dir.exists():
            return
        for png_path in self.seals_icons_dir.glob("*.png"):
            img = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            if img.ndim == 3 and img.shape[2] == 3:
                alpha = np.full((img.shape[0], img.shape[1], 1), 255, dtype=np.uint8)
                img = np.concatenate([img, alpha], axis=2)
            if img.ndim == 3 and img.shape[2] == 4:
                h, w = img.shape[:2]
                for target, max_side in ((self._icons, 44), (self._seal_previews, 64)):
                    scale = max_side / max(w, h)
                    size = (max(1, round(w * scale)), max(1, round(h * scale)))
                    target[png_path.stem] = cv2.resize(img, size, interpolation=cv2.INTER_AREA)

    def mark_dirty(self) -> None:
        """Принудительно обновляет GPU-текстуру HUD на следующем кадре."""
        self._force_dirty = True

    def show_jutsu_banner(self, jutsu: JutsuDefinition, easy_mode: bool = False) -> None:
        """Показывает название сработавшей техники и её цепочку печатей."""
        self._active_banner_jutsu = jutsu
        self._banner_sequence = jutsu.active_sequence(easy_mode)
        self._banner_until = time.monotonic() + self.banner_duration_sec
        self._force_dirty = True

    def render_gpu_layer(
        self,
        width: int,
        height: int,
        state: HUDState,
    ) -> tuple[np.ndarray, bool]:
        """
        Рендерит прозрачный BGRA-слой для GPU с частотой ~30 Гц (или мгновенно при событии).
        Возвращает (bgra_array, updated_this_call). Между обновлениями нагрузка на CPU = 0%.
        """
        now = time.monotonic()
        need_alloc = (
            self._bgra_buffer is None
            or self._bgra_buffer.shape[0] != height
            or self._bgra_buffer.shape[1] != width
        )
        if need_alloc:
            self._bgra_buffer = np.zeros((height, width, 4), dtype=np.uint8)
            self._force_dirty = True

        assert self._bgra_buffer is not None
        if not self._force_dirty and (now - self._last_hud_render_ts) < self._refresh_interval:
            return self._bgra_buffer, False

        self._bgra_buffer.fill(0)
        if state.debug_skeleton and state.hands:
            self._draw_skeleton_bgra(self._bgra_buffer, state.hands)

        self.draw(self._bgra_buffer, state)
        self._last_hud_render_ts = now
        self._force_dirty = False
        return self._bgra_buffer, True

    @staticmethod
    def _draw_skeleton_bgra(canvas_bgra: np.ndarray, hands: list[HandData]) -> None:
        h, w = canvas_bgra.shape[:2]
        for hand in hands:
            pts_px = [(int(lm[0] * w), int(lm[1] * h)) for lm in hand.landmarks]
            for i, j in _HAND_CONNECTIONS:
                cv2.line(canvas_bgra, pts_px[i], pts_px[j], (110, 245, 160, 230), 2, cv2.LINE_AA)
            for px, py in pts_px:
                cv2.circle(canvas_bgra, (px, py), 4, (70, 175, 255, 255), -1, cv2.LINE_AA)
            wx, wy = pts_px[0]
            put_text_utf8(
                canvas_bgra,
                f"{hand.handedness} ({hand.score:.2f})",
                (max(8, wx - 35), min(h - 36, wy + 12)),
                size=14,
                color_bgr=(110, 255, 175),
            )

    def draw(self, canvas: np.ndarray, state: HUDState) -> np.ndarray:
        """Рисует весь HUD поверх BGR или BGRA холста."""
        h, w = canvas.shape[:2]

        self._draw_top_left_seal_box(canvas, state)
        self._draw_top_right_status(canvas, state, w)

        if state.training_mode and state.training_hint is not None:
            self._draw_training_panel(canvas, state.training_hint, w, h)

        self._draw_buffer_chain(canvas, state, w, h)
        self._draw_jutsu_banner(canvas, w)
        self._draw_bottom_hotkeys(canvas, w, h)
        return canvas

    def _draw_top_left_seal_box(self, canvas: np.ndarray, state: HUDState) -> None:
        draw_panel(canvas, 12, 12, 290, 110, bg_bgr=(18, 20, 28), alpha=0.72, border_bgr=(70, 140, 235))

        mode_tag = "ML" if self.classifier.is_ml_loaded else "RULES"
        mode_color = (110, 240, 145) if mode_tag == "ML" else (90, 205, 255)
        put_text_utf8(canvas, f"Печать [{mode_tag}]", (22, 18), size=14, color_bgr=mode_color)

        lbl = state.smoother.stable_label
        disp = self.classifier.get_display_name(lbl)
        seal_color = (255, 255, 255) if lbl != "none" else (155, 160, 175)
        put_text_utf8(canvas, disp, (22, 40), size=20, color_bgr=seal_color)

        conf = state.smoother.stable_confidence if lbl != "none" else 0.0
        preview = self._seal_previews.get(lbl)
        conf_width = 180
        if preview is not None:
            icon_h, icon_w = preview.shape[:2]
            overlay_bgra(canvas, preview, 280 - icon_w, 58 - icon_h // 2)
            conf_width = 142
        draw_progress_bar(canvas, 22, 74, conf_width, 8, conf, fill_bgr=(80, 215, 120))
        put_text_utf8(
            canvas, f"{int(conf * 100):d}%", (30 + conf_width, 68), size=14, color_bgr=(215, 220, 230)
        )

        draw_progress_bar(
            canvas,
            22,
            92,
            252,
            7,
            state.smoother.hold_progress,
            fill_bgr=(40, 170, 255),
        )

    def _draw_top_right_status(self, canvas: np.ndarray, state: HUDState, width: int) -> None:
        box_w = 236
        x1 = width - box_w - 12
        draw_panel(canvas, x1, 12, width - 12, 104, bg_bgr=(18, 20, 28), alpha=0.72)

        if self.show_fps:
            fps_color = (100, 245, 135) if state.fps >= 55.0 else (75, 195, 255)
            put_text_utf8(
                canvas,
                f"GPU FPS: {state.fps:5.1f}  |  CV: {state.cv_fps:4.1f}",
                (x1 + 12, 16),
                size=15,
                color_bgr=fps_color,
            )

        gpu_short = state.gpu_name[:28] if state.gpu_name else "CPU Fallback"
        put_text_utf8(canvas, gpu_short, (x1 + 12, 42), size=12, color_bgr=(165, 195, 245))

        badges: list[tuple[str, tuple[int, int, int]]] = []
        if state.easy_mode:
            badges.append(("EASY", (50, 195, 255)))
        if state.training_mode:
            badges.append(("TRAIN", (130, 235, 140)))
        if state.debug_skeleton:
            badges.append(("DEBUG", (255, 195, 95)))
        if not state.sound_enabled:
            badges.append(("MUTE", (120, 120, 245)))

        bx = x1 + 12
        for text, col in badges:
            put_text_utf8(canvas, text, (bx, 68), size=13, color_bgr=col)
            bx += 48

    def _draw_training_panel(
        self,
        canvas: np.ndarray,
        hint: TrainingHint,
        width: int,
        height: int,
    ) -> None:
        next_seal = hint.next_seal
        preview = self._seal_previews.get(next_seal) if next_seal is not None else None
        panel_y2 = height - 92
        panel_y1 = panel_y2 - 64
        if next_seal is not None:
            panel_y1 -= 32 if preview is None else preview.shape[0] + 12
        draw_panel(
            canvas,
            12,
            panel_y1,
            width - 12,
            panel_y2,
            bg_bgr=(22, 26, 36),
            alpha=0.72,
            border_bgr=(85, 175, 120),
        )
        header = f"Тренировка [N — сменить]: {hint.jutsu.title_ru}"
        put_text_utf8(canvas, header, (22, panel_y1 + 6), size=15, color_bgr=(175, 240, 190))

        sx = 22
        sy = panel_y1 + 32
        for idx, seal in enumerate(hint.sequence):
            short = self.classifier.get_short_name(seal)
            if idx < hint.matched_steps:
                col = (95, 245, 130)
                prefix = "✓ "
            elif idx == hint.matched_steps:
                col = (55, 210, 255)
                prefix = "▶ "
            else:
                col = (155, 160, 175)
                prefix = ""

            tw, _ = put_text_utf8(canvas, f"{prefix}{short}", (sx, sy), size=16, color_bgr=col)
            sx += tw + 8
            if idx < len(hint.sequence) - 1:
                aw, _ = put_text_utf8(canvas, "→", (sx, sy), size=15, color_bgr=(120, 125, 140))
                sx += aw + 8

        if next_seal is not None:
            x, y = 22, panel_y1 + 60
            if preview is not None:
                icon_h, icon_w = preview.shape[:2]
                overlay_bgra(canvas, preview, x, y)
                x += icon_w + 12
                y += max(0, (icon_h - 24) // 2)

            name = self.classifier.get_short_name(next_seal)
            put_text_utf8(canvas, f"Покажи печать «{name}»", (x, y), size=20, color_bgr=(55, 210, 255))

    def _draw_buffer_chain(self, canvas: np.ndarray, state: HUDState, width: int, height: int) -> None:
        y1 = height - 86
        y2 = height - 34
        draw_panel(canvas, 12, y1, width - 12, y2, bg_bgr=(16, 18, 25), alpha=0.74)

        if not state.buffer:
            put_text_utf8(
                canvas,
                "Цепочка печатей пуста — сложите печать перед камерой",
                (22, y1 + 14),
                size=15,
                color_bgr=(155, 162, 178),
            )
            return

        x = 22
        for idx, seal in enumerate(state.buffer):
            icon = self._icons.get(seal)
            if icon is not None:
                overlay_bgra(canvas, icon, x, y1 + (52 - icon.shape[0]) // 2)
                x += 48
            else:
                short = self.classifier.get_short_name(seal)
                tw, _ = put_text_utf8(canvas, f"[{short}]", (x, y1 + 12), size=16, color_bgr=(85, 205, 255))
                x += tw + 6

            if idx < len(state.buffer) - 1:
                aw, _ = put_text_utf8(canvas, "›", (x, y1 + 12), size=16, color_bgr=(135, 140, 155))
                x += aw + 6

        if state.buffer_timeout > 0:
            ratio = state.buffer_time_left / state.buffer_timeout
            draw_progress_bar(
                canvas,
                width - 132,
                y1 + 21,
                108,
                8,
                ratio,
                fill_bgr=(65, 175, 255),
            )

    def _draw_jutsu_banner(self, canvas: np.ndarray, width: int) -> None:
        jutsu = self._active_banner_jutsu
        if jutsu is None:
            return
        if time.monotonic() >= self._banner_until:
            self._active_banner_jutsu = None
            return

        x, y = 12, 122
        panel_width = min(326, width - 24)
        cell_size = 50
        columns = max(1, (panel_width - 20) // cell_size)
        rows = (len(self._banner_sequence) + columns - 1) // columns
        draw_panel(
            canvas,
            x,
            y,
            x + panel_width,
            y + 43 + rows * cell_size,
            bg_bgr=(14, 18, 30),
            alpha=0.82,
            border_bgr=(45, 175, 255),
        )
        put_text_utf8(canvas, jutsu.title_ru, (x + 10, y + 9), size=20, color_bgr=(245, 248, 255))

        for idx, seal in enumerate(self._banner_sequence):
            row, col = divmod(idx, columns)
            icon_x = x + 10 + col * cell_size
            icon_y = y + 38 + row * cell_size
            icon = self._icons.get(seal)
            if icon is None:
                put_text_utf8(
                    canvas, self.classifier.get_short_name(seal), (icon_x, icon_y + 12),
                    size=13, color_bgr=(85, 205, 255),
                )
            else:
                overlay_bgra(canvas, icon, icon_x, icon_y + (44 - icon.shape[0]) // 2)

    @staticmethod
    def _draw_bottom_hotkeys(canvas: np.ndarray, width: int, height: int) -> None:
        draw_panel(canvas, 0, height - 28, width, height, bg_bgr=(10, 12, 16), alpha=0.84, border_bgr=None)
        hint_line = "[Q] Выход  [F] Полный экран  [D] Скелет  [R] Сброс  [T] Тренировка  [N] Техника  [E] Easy  [M] Звук  [1-4] Эффекты"
        put_text_utf8(
            canvas,
            hint_line,
            (width // 2, height - 24),
            size=12,
            color_bgr=(190, 196, 210),
            outline=False,
            center_x=True,
        )
