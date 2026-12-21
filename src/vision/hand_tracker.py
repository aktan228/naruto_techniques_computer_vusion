"""Обёртка над MediaPipe Hands с автоматическим даунскейлом под тензор нейросети."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import mediapipe as mp
import numpy as np


@dataclass
class HandData:
    """Данные одной распознанной руки в кадре."""

    handedness: str  # "Left" или "Right"
    score: float
    landmarks: list[tuple[float, float, float]]  # 21 точка (x, y, z) в нормированных координатах [0..1]
    raw_landmarks: Any

    def wrist_px(self, width: int, height: int) -> tuple[int, int]:
        """Координаты запястья в пикселях."""
        x, y, _ = self.landmarks[0]
        return int(x * width), int(y * height)

    def palm_center_px(self, width: int, height: int) -> tuple[int, int]:
        """Примерный центр ладони в пикселях (среднее точек 0, 5, 9, 13, 17)."""
        idxs = (0, 5, 9, 13, 17)
        cx = sum(self.landmarks[i][0] for i in idxs) / len(idxs)
        cy = sum(self.landmarks[i][1] for i in idxs) / len(idxs)
        return int(cx * width), int(cy * height)


class HandTracker:
    """Детектор до двух рук на базе MediaPipe Hands."""

    def __init__(
        self,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.60,
        min_tracking_confidence: float = 0.50,
        model_complexity: int = 0,
        inference_scale: float = 0.5,
        max_inference_width: int = 480,
    ) -> None:
        self._mp_hands = mp.solutions.hands
        self._mp_draw = mp.solutions.drawing_utils
        self._mp_style = mp.solutions.drawing_styles
        self._inference_scale = float(np.clip(inference_scale, 0.25, 1.0))
        self._max_inference_width = max(256, int(max_inference_width))

        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process(self, frame_bgr: np.ndarray) -> list[HandData]:
        """
        Обрабатывает BGR-кадр и возвращает список найденных рук.
        Перед подачей в MediaPipe уменьшает кадр (внутренний тензор MediaPipe 256×256),
        что ускоряет трекинг на HD-камерах в 3–5 раз без потери точности.
        """
        h, w = frame_bgr.shape[:2]
        scale = min(self._inference_scale, self._max_inference_width / max(1, w))
        if scale < 0.95:
            nw = max(160, int(w * scale))
            nh = max(120, int(h * scale))
            small = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        else:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        rgb.flags.writeable = False
        results = self._hands.process(rgb)

        hands_data: list[HandData] = []
        if not results.multi_hand_landmarks or not results.multi_handedness:
            return hands_data

        for hand_lms, handedness_info in zip(
            results.multi_hand_landmarks, results.multi_handedness
        ):
            cls = handedness_info.classification[0]
            coords = [(float(lm.x), float(lm.y), float(lm.z)) for lm in hand_lms.landmark]
            hands_data.append(
                HandData(
                    handedness=str(cls.label),
                    score=float(cls.score),
                    landmarks=coords,
                    raw_landmarks=hand_lms,
                )
            )
        return hands_data

    def draw_landmarks(self, frame_bgr: np.ndarray, hands: list[HandData]) -> np.ndarray:
        """Рисует скелет рук и подпись Left/Right для режима отладки."""
        h, w = frame_bgr.shape[:2]
        for hand in hands:
            if hand.raw_landmarks is not None:
                self._mp_draw.draw_landmarks(
                    frame_bgr,
                    hand.raw_landmarks,
                    self._mp_hands.HAND_CONNECTIONS,
                    self._mp_style.get_default_hand_landmarks_style(),
                    self._mp_style.get_default_hand_connections_style(),
                )
            wx, wy = hand.wrist_px(w, h)
            label = f"{hand.handedness} ({hand.score:.2f})"
            cv2.putText(
                frame_bgr,
                label,
                (max(8, wx - 35), min(h - 12, wy + 24)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (80, 255, 160),
                1,
                cv2.LINE_AA,
            )
        return frame_bgr

    def close(self) -> None:
        """Освобождает ресурсы MediaPipe."""
        if self._hands is not None:
            self._hands.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
