"""Утилиты отрисовки: панели, прогресс-бары и кэшированный UTF-8 текст (BGR и прозрачный BGRA для GPU)."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.utils.config import resolve_path

_FONT_CACHE: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
_TEXT_BITMAP_CACHE: OrderedDict[
    tuple[str, int, tuple[int, int, int], bool], np.ndarray
] = OrderedDict()
_MAX_TEXT_CACHE = 320


def _get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]

    candidates: list[Path] = []
    fonts_dir = resolve_path("assets/fonts")
    if fonts_dir.exists():
        candidates.extend(sorted(fonts_dir.glob("*.ttf")))
        candidates.extend(sorted(fonts_dir.glob("*.otf")))

    system_fonts = [
        Path("C:/Windows/Fonts/segoeuib.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
    ]
    candidates.extend(system_fonts)

    for font_path in candidates:
        if font_path.exists():
            try:
                font = ImageFont.truetype(str(font_path), size=size)
                _FONT_CACHE[size] = font
                return font
            except Exception:
                continue

    fallback = ImageFont.load_default()
    _FONT_CACHE[size] = fallback
    return fallback


def _render_text_rgba(
    text: str,
    size: int,
    color_bgr: tuple[int, int, int],
    outline: bool = True,
) -> np.ndarray:
    key = (text, size, color_bgr, outline)
    if key in _TEXT_BITMAP_CACHE:
        _TEXT_BITMAP_CACHE.move_to_end(key)
        return _TEXT_BITMAP_CACHE[key]

    font = _get_font(size)
    dummy = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    draw = ImageDraw.Draw(dummy)
    stroke_w = 2 if outline else 0
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_w)
    w = max(2, bbox[2] - bbox[0] + 6)
    h = max(2, bbox[3] - bbox[1] + 6)

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    rgb = (color_bgr[2], color_bgr[1], color_bgr[0], 255)
    draw.text(
        (3 - bbox[0], 3 - bbox[1]),
        text,
        font=font,
        fill=rgb,
        stroke_width=stroke_w,
        stroke_fill=(12, 12, 16, 230) if outline else None,
    )

    arr_rgba = np.array(img, dtype=np.uint8)
    arr_bgra = np.ascontiguousarray(arr_rgba[:, :, [2, 1, 0, 3]])

    _TEXT_BITMAP_CACHE[key] = arr_bgra
    if len(_TEXT_BITMAP_CACHE) > _MAX_TEXT_CACHE:
        _TEXT_BITMAP_CACHE.popitem(last=False)
    return arr_bgra


def overlay_bgra(canvas: np.ndarray, sprite_bgra: np.ndarray, x: int, y: int) -> np.ndarray:
    """Накладывает BGRA-спрайт как на BGR (3 канала), так и на прозрачный BGRA-слой GPU (4 канала)."""
    fh, fw = canvas.shape[:2]
    sh, sw = sprite_bgra.shape[:2]

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(fw, x + sw)
    y2 = min(fh, y + sh)
    if x1 >= x2 or y1 >= y2:
        return canvas

    sx1 = x1 - x
    sy1 = y1 - y
    sx2 = sx1 + (x2 - x1)
    sy2 = sy1 + (y2 - y1)

    roi = canvas[y1:y2, x1:x2]
    sub = sprite_bgra[sy1:sy2, sx1:sx2]
    sa = sub[:, :, 3:4].astype(np.uint16)

    if canvas.shape[2] == 3:
        inv = 255 - sa
        roi[:] = ((roi.astype(np.uint16) * inv + sub[:, :, :3].astype(np.uint16) * sa) // 255).astype(
            np.uint8
        )
    else:
        # Альфа-композитинг поверх прозрачного BGRA-буфера HUD (целочисленная арифметика без float32)
        da = roi[:, :, 3:4].astype(np.uint16)
        inv_sa = 255 - sa
        out_a = sa + (da * inv_sa) // 255
        safe_a = np.maximum(out_a, 1)
        out_bgr = (
            sub[:, :, :3].astype(np.uint32) * sa * 255
            + roi[:, :, :3].astype(np.uint32) * da * inv_sa
        ) // (safe_a.astype(np.uint32) * 255)
        roi[:, :, :3] = out_bgr.astype(np.uint8)
        roi[:, :, 3:4] = out_a.astype(np.uint8)

    return canvas


def put_text_utf8(
    canvas: np.ndarray,
    text: str,
    pos: tuple[int, int],
    size: int = 18,
    color_bgr: tuple[int, int, int] = (245, 245, 245),
    outline: bool = True,
    center_x: bool = False,
) -> tuple[int, int]:
    """Рисует кириллический/Unicode-текст из кэша на BGR или BGRA холсте."""
    if not text:
        return 0, 0
    bitmap = _render_text_rgba(text, size=size, color_bgr=color_bgr, outline=outline)
    bh, bw = bitmap.shape[:2]
    x, y = pos
    if center_x:
        x = x - bw // 2
    overlay_bgra(canvas, bitmap, x, y)
    return bw, bh


def draw_panel(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    bg_bgr: tuple[int, int, int] = (20, 22, 28),
    alpha: float = 0.68,
    border_bgr: tuple[int, int, int] | None = (75, 85, 105),
    border_thickness: int = 1,
) -> None:
    """Рисует полупрозрачную плашку на BGR-кадре или напрямую в прозрачный BGRA-буфер GPU."""
    fh, fw = canvas.shape[:2]
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(fw, x2), min(fh, y2)
    if cx1 >= cx2 or cy1 >= cy2:
        return

    if canvas.shape[2] == 4:
        a_u8 = int(np.clip(alpha * 255.0, 0, 255))
        canvas[cy1:cy2, cx1:cx2] = (bg_bgr[0], bg_bgr[1], bg_bgr[2], a_u8)
        if border_bgr is not None and border_thickness > 0:
            cv2.rectangle(
                canvas,
                (cx1, cy1),
                (cx2 - 1, cy2 - 1),
                (border_bgr[0], border_bgr[1], border_bgr[2], 245),
                border_thickness,
                cv2.LINE_AA,
            )
        return

    roi = canvas[cy1:cy2, cx1:cx2]
    fill = np.full_like(roi, bg_bgr, dtype=np.uint8)
    cv2.addWeighted(fill, alpha, roi, 1.0 - alpha, 0.0, dst=roi)
    if border_bgr is not None and border_thickness > 0:
        cv2.rectangle(canvas, (cx1, cy1), (cx2 - 1, cy2 - 1), border_bgr, border_thickness, cv2.LINE_AA)


def draw_progress_bar(
    canvas: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    progress: float,
    fill_bgr: tuple[int, int, int] = (55, 185, 255),
    bg_bgr: tuple[int, int, int] = (45, 48, 58),
) -> None:
    """Рисует полосу прогресса на BGR или BGRA холсте."""
    p = float(np.clip(progress, 0.0, 1.0))
    is_bgra = canvas.shape[2] == 4
    bg_col = (*bg_bgr, 225) if is_bgra else bg_bgr
    fill_col = (*fill_bgr, 255) if is_bgra else fill_bgr
    brd_col = (95, 100, 115, 240) if is_bgra else (95, 100, 115)

    cv2.rectangle(canvas, (x, y), (x + width, y + height), bg_col, -1)
    if p > 0.01:
        fill_w = max(2, int(width * p))
        cv2.rectangle(canvas, (x, y), (x + fill_w, y + height), fill_col, -1)
    cv2.rectangle(canvas, (x, y), (x + width, y + height), brd_col, 1)
