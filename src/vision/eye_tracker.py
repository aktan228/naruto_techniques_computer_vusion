"""Быстрый детектор глаз на базе OpenCV Haar Cascades для эффекта Шарингана."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class EyeData:
    """Нормированные координаты и радиус радужки одного глаза."""

    x: float       # центр X в [0..1]
    y: float       # центр Y в [0..1]
    radius: float  # радиус радужки в долях высоты кадра


class EyeTracker:
    """
    Детектор лица и глаз на базе встроенных каскадов OpenCV.
    Работает на уменьшенном кадре (~480px) и уточняет центр зрачка по тёмному ядру радужки.
    """

    def __init__(self, max_inference_width: int = 480) -> None:
        self._max_inference_width = max(240, int(max_inference_width))
        cascades_dir = cv2.data.haarcascades
        self._face_cascade = cv2.CascadeClassifier(
            cascades_dir + "haarcascade_frontalface_default.xml"
        )
        self._eye_cascade = cv2.CascadeClassifier(
            cascades_dir + "haarcascade_eye.xml"
        )
        self._ready = not self._face_cascade.empty() and not self._eye_cascade.empty()
        if not self._ready:
            logger.warning("Не удалось загрузить Haar-каскады OpenCV для детекции глаз.")

    @staticmethod
    def _refine_pupil_center(eye_gray: np.ndarray) -> tuple[float, float]:
        """Уточняет центр зрачка внутри рамки глаза по наиболее тёмной области."""
        eh, ew = eye_gray.shape[:2]
        if eh < 6 or ew < 6:
            return ew * 0.5, eh * 0.5

        # Отсекаем края (брови/веки), оставляем центральные 55% области глаза
        x0, x1 = int(ew * 0.22), max(int(ew * 0.78), int(ew * 0.22) + 2)
        y0, y1 = int(eh * 0.25), max(int(eh * 0.78), int(eh * 0.25) + 2)
        patch = eye_gray[y0:y1, x0:x1].astype(np.float32)
        if patch.size == 0:
            return ew * 0.5, eh * 0.5

        # Вес пропорционален темноте пикселя (зрачок/радужка темнее склеры и кожи)
        inv = np.maximum(0.0, float(np.percentile(patch, 45)) - patch)
        weights = inv * inv
        total = float(np.sum(weights))
        if total <= 1e-4:
            return ew * 0.5, eh * 0.5

        ys, xs = np.mgrid[y0:y1, x0:x1]
        cx = float(np.sum(xs * weights) / total)
        cy = float(np.sum(ys * weights) / total)
        return cx, cy

    def process(self, frame_bgr: np.ndarray) -> list[EyeData]:
        """Возвращает до 2 найденных глаз (слева направо) в нормированных координатах."""
        if not self._ready or frame_bgr is None or frame_bgr.size == 0:
            return []

        h, w = frame_bgr.shape[:2]
        scale = min(1.0, self._max_inference_width / max(1, w))
        if scale < 0.95:
            nw = max(160, int(w * scale))
            nh = max(120, int(h * scale))
            small = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        else:
            small = frame_bgr
            nw, nh = w, h

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        min_face = max(44, int(min(nw, nh) * 0.14))
        faces = self._face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.15,
            minNeighbors=5,
            minSize=(min_face, min_face),
        )
        if len(faces) == 0:
            return []

        # Берём самое крупное лицо в кадре
        fx, fy, fw, fh = max(faces, key=lambda f: int(f[2]) * int(f[3]))

        # Ищем глаза только в верхней половине лица, чтобы исключить нос и рот
        roi_y0 = fy + int(fh * 0.14)
        roi_y1 = fy + int(fh * 0.56)
        roi_x0 = fx + int(fw * 0.06)
        roi_x1 = fx + int(fw * 0.94)
        if roi_y1 <= roi_y0 + 10 or roi_x1 <= roi_x0 + 10:
            return []

        face_upper = gray[roi_y0:roi_y1, roi_x0:roi_x1]
        min_eye = max(12, int(fw * 0.11))
        max_eye = max(min_eye + 4, int(fw * 0.42))

        raw_eyes = self._eye_cascade.detectMultiScale(
            face_upper,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(min_eye, min_eye),
            maxSize=(max_eye, max_eye),
        )
        if len(raw_eyes) == 0:
            return []

        roi_w = roi_x1 - roi_x0
        left_cand: tuple[int, int, int, int] | None = None
        right_cand: tuple[int, int, int, int] | None = None

        for ex, ey, ew, eh in raw_eyes:
            cx_local = ex + ew * 0.5
            area = int(ew) * int(eh)
            if cx_local < roi_w * 0.5:
                if left_cand is None or area > int(left_cand[2]) * int(left_cand[3]):
                    left_cand = (int(ex), int(ey), int(ew), int(eh))
            else:
                if right_cand is None or area > int(right_cand[2]) * int(right_cand[3]):
                    right_cand = (int(ex), int(ey), int(ew), int(eh))

        selected = [c for c in (left_cand, right_cand) if c is not None]
        if not selected:
            return []

        result: list[EyeData] = []
        for ex, ey, ew, eh in selected:
            eye_patch = face_upper[ey : ey + eh, ex : ex + ew]
            px, py = self._refine_pupil_center(eye_patch)
            abs_x = roi_x0 + ex + px
            abs_y = roi_y0 + ey + py
            norm_x = float(np.clip(abs_x / nw, 0.0, 1.0))
            norm_y = float(np.clip(abs_y / nh, 0.0, 1.0))
            norm_r = float(np.clip((eh * 0.21) / nh, 0.011, 0.055))
            result.append(EyeData(x=norm_x, y=norm_y, radius=norm_r))

        result.sort(key=lambda e: e.x)
        return result

    def close(self) -> None:
        """Освобождает ресурсы детектора."""
        return None
