"""
Асинхронный фоновый конвейер CV (MediaPipe Hands + Classifier + SelfieSegmentation).
Позволяет GPU-рендеру работать на 120–240+ FPS независимо от скорости CPU-инференса TFLite.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import threading

import numpy as np

from src.recognition.seal_classifier import PredictionResult, SealClassifier
from src.utils.fps import FPSCounter
from src.vision.eye_tracker import EyeData, EyeTracker
from src.vision.hand_tracker import HandData, HandTracker
from src.vision.segmentation import PersonSegmenter


@dataclass
class VisionSnapshot:
    """Атомарный снимок последних результатов компьютерного зрения."""

    frame_id: int = 0
    hands: list[HandData] = field(default_factory=list)
    prediction: PredictionResult = field(
        default_factory=lambda: PredictionResult("none", 1.0, "empty")
    )
    mask_u8: np.ndarray | None = None
    eyes: list[EyeData] = field(default_factory=list)
    cv_fps: float = 0.0


class AsyncVisionPipeline:
    """Обрабатывает новые кадры с камеры в выделенном потоке без блокировки GPU-рендера."""

    def __init__(
        self,
        hand_tracker: HandTracker,
        segmenter: PersonSegmenter,
        classifier: SealClassifier,
        eye_tracker: EyeTracker | None = None,
    ) -> None:
        self.hand_tracker = hand_tracker
        self.segmenter = segmenter
        self.classifier = classifier
        self.eye_tracker = eye_tracker

        self._in_lock = threading.Lock()
        self._out_lock = threading.Lock()
        self._wake_event = threading.Event()

        self._pending_frame_id: int = -1
        self._pending_frame: np.ndarray | None = None
        self._need_segmentation: bool = False
        self._need_eyes: bool = False

        self._snapshot = VisionSnapshot()
        self._fps_counter = FPSCounter(window_size=25)
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Запускает фоновый поток инференса."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="AsyncVisionThread",
            daemon=True,
        )
        self._thread.start()

    def submit(
        self,
        frame_id: int,
        frame_bgr: np.ndarray,
        need_segmentation: bool,
        need_eyes: bool = False,
    ) -> None:
        """Неблокирующе отправляет свежий кадр камеры на обработку, если его ID изменился."""
        with self._in_lock:
            self._need_segmentation = need_segmentation
            self._need_eyes = need_eyes
            if frame_id == self._pending_frame_id:
                return
            self._pending_frame_id = frame_id
            self._pending_frame = frame_bgr
        self._wake_event.set()

    def get_snapshot(self) -> VisionSnapshot:
        """Возвращает последний готовый результат распознавания."""
        with self._out_lock:
            return self._snapshot

    def _worker_loop(self) -> None:
        last_processed_id = -1
        while self._running:
            self._wake_event.wait(timeout=0.05)
            self._wake_event.clear()
            if not self._running:
                break

            with self._in_lock:
                fid = self._pending_frame_id
                frame = self._pending_frame
                need_seg = self._need_segmentation
                need_eyes = self._need_eyes

            if frame is None or fid == last_processed_id:
                continue

            last_processed_id = fid
            hands = self.hand_tracker.process(frame)
            pred = self.classifier.predict(hands)
            mask_u8 = self.segmenter.get_mask_u8(frame) if need_seg else None
            eyes = (
                self.eye_tracker.process(frame)
                if (need_eyes and self.eye_tracker is not None)
                else []
            )
            cv_fps = self._fps_counter.tick()

            snap = VisionSnapshot(
                frame_id=fid,
                hands=hands,
                prediction=pred,
                mask_u8=mask_u8,
                eyes=eyes,
                cv_fps=cv_fps,
            )
            with self._out_lock:
                self._snapshot = snap

    def stop(self) -> None:
        """Останавливает поток и закрывает модели MediaPipe."""
        self._running = False
        self._wake_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        self.hand_tracker.close()
        self.segmenter.close()
        if self.eye_tracker is not None:
            self.eye_tracker.close()
