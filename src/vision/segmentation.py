"""Быстрая сегментация силуэта пользователя для GPU-шейдера теневых клонов."""

from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np


class PersonSegmenter:
    """
    Сегментация силуэта на базе MediaPipe Selfie Segmentation.
    Работает на разрешении 320×180 (внутренний тензор модели 256×144),
    а апскейл до FullHD/HD выполняет GPU аппаратной билинейной фильтрацией.
    """

    MASK_WIDTH = 320
    MASK_HEIGHT = 180

    def __init__(self, model_selection: int = 1, threshold: float = 0.55) -> None:
        self._threshold = float(np.clip(threshold, 0.1, 0.95))
        self._mp_seg = mp.solutions.selfie_segmentation
        self._segmenter = self._mp_seg.SelfieSegmentation(model_selection=model_selection)

    def get_mask_u8(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Возвращает компактную сглаженную маску uint8 размера (180, 320) в диапазоне [0..255]
        для мгновенной загрузки в одноканальную R8-текстуру видеокарты.
        """
        small = cv2.resize(
            frame_bgr,
            (self.MASK_WIDTH, self.MASK_HEIGHT),
            interpolation=cv2.INTER_LINEAR,
        )
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._segmenter.process(rgb)
        if result.segmentation_mask is None:
            return np.zeros((self.MASK_HEIGHT, self.MASK_WIDTH), dtype=np.uint8)

        raw = result.segmentation_mask
        # Мягкий переход вокруг порога для аккуратного края клонов
        lo = max(0.05, self._threshold - 0.15)
        hi = min(0.98, self._threshold + 0.15)
        alpha = np.clip((raw - lo) / max(1e-4, hi - lo), 0.0, 1.0)
        mask_u8 = (alpha * 255.0).astype(np.uint8)
        mask_u8 = cv2.GaussianBlur(mask_u8, (5, 5), 0)
        return np.ascontiguousarray(mask_u8)

    def get_mask(self, frame_bgr: np.ndarray, smooth: bool = True) -> np.ndarray:
        """Возвращает полноразмерную float32 маску [0..1] (для CPU fallback-режима)."""
        h, w = frame_bgr.shape[:2]
        mask_u8 = self.get_mask_u8(frame_bgr)
        full_u8 = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_LINEAR)
        if smooth:
            full_u8 = cv2.GaussianBlur(full_u8, (7, 7), 0)
        return full_u8.astype(np.float32) / 255.0

    def close(self) -> None:
        """Освобождает ресурсы MediaPipe Selfie Segmentation."""
        if self._segmenter is not None:
            self._segmenter.close()

    def __enter__(self) -> "PersonSegmenter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
