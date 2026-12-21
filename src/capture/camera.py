"""Высокоскоростной захват видео с веб-камеры (MJPG + фоновый поток + zero-copy чтение)."""

from __future__ import annotations

import platform
import threading
import time

import cv2
import numpy as np

from src.utils.fps import FPSCounter


class CameraError(RuntimeError):
    """Ошибка открытия или чтения веб-камеры."""


class Camera:
    """Обёртка над cv2.VideoCapture с аппаратным MJPG и неблокирующим доступом к кадрам."""

    def __init__(
        self,
        index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 60,
        mirror: bool = True,
        threaded: bool = True,
    ) -> None:
        self.index = index
        self.width = max(width, 640)
        self.height = max(height, 480)
        self.fps = max(fps, 15)
        self.mirror = mirror
        self.threaded = threaded

        self.cap: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._frame_id: int = 0
        self._cam_fps_counter = FPSCounter(window_size=30)
        self._running = False
        self._thread: threading.Thread | None = None
        self._read_error: str | None = None

    @property
    def actual_fps(self) -> float:
        """Реальная частота поступления новых кадров от аппаратной веб-камеры."""
        return self._cam_fps_counter.fps

    def open(self) -> None:
        """Открывает камеру с MJPG-кодеком (снимает лимит 7–10 FPS YUY2 на 720p/1080p)."""
        if cv2.ocl.haveOpenCL():
            cv2.ocl.setUseOpenCL(True)

        if platform.system() == "Windows":
            self.cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(self.index)
        else:
            self.cap = cv2.VideoCapture(self.index)

        if self.cap is None or not self.cap.isOpened():
            self.release()
            raise CameraError(
                f"Не удалось открыть веб-камеру с индексом {self.index}. "
                "Проверьте подключение камеры и config/settings.yaml."
            )

        mjpg = cv2.VideoWriter_fourcc(*"MJPG")
        # В DirectShow порядок установки свойств критичен для разблокировки 30/60 FPS в HD
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FOURCC, mjpg)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        self.cap.set(cv2.CAP_PROP_FOURCC, mjpg)

        ret, first_frame = self.cap.read()
        if not ret or first_frame is None:
            self.release()
            raise CameraError(
                f"Камера {self.index} открылась, но не возвращает кадры."
            )

        self._latest_frame = self._postprocess(first_frame)
        self._frame_id = 1
        self._cam_fps_counter.tick()
        self._read_error = None

        if self.threaded:
            self._running = True
            self._thread = threading.Thread(target=self._reader_loop, name="CameraThread", daemon=True)
            self._thread.start()

    def _postprocess(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        if w < 640 or h < 480:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        if self.mirror:
            frame = cv2.flip(frame, 1)
        return np.ascontiguousarray(frame)

    def _reader_loop(self) -> None:
        failures = 0
        while self._running and self.cap is not None:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                failures += 1
                if failures > 20:
                    self._read_error = "Потеряно соединение с веб-камерой."
                    self._running = False
                    break
                time.sleep(0.005)
                continue

            failures = 0
            processed = self._postprocess(frame)
            with self._lock:
                self._latest_frame = processed
                self._frame_id += 1
                self._cam_fps_counter.tick()

    def read_latest(self) -> tuple[int, np.ndarray]:
        """
        Возвращает (frame_id, frame_bgr) БЕЗ лишнего копирования памяти.
        Идеально для 120+ FPS GPU-рендера (только для чтения!).
        """
        if self.cap is None:
            raise CameraError("Камера не открыта. Сначала вызовите open().")

        if self.threaded:
            if self._read_error:
                raise CameraError(self._read_error)
            with self._lock:
                if self._latest_frame is None:
                    raise CameraError("Кадр с камеры ещё не готов.")
                return self._frame_id, self._latest_frame

        ret, frame = self.cap.read()
        if not ret or frame is None:
            raise CameraError("Не удалось прочитать кадр с веб-камеры.")
        self._frame_id += 1
        self._cam_fps_counter.tick()
        self._latest_frame = self._postprocess(frame)
        return self._frame_id, self._latest_frame

    def read(self) -> np.ndarray:
        """Возвращает копию актуального кадра BGR (для обратной совместимости со скриптами)."""
        _, frame = self.read_latest()
        return frame.copy()

    def release(self) -> None:
        """Останавливает поток чтения и освобождает камеру."""
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None

        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
