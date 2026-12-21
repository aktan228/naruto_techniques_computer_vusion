"""Воспроизведение звуков печатей и техник (файлы WAV/OGG + процедурный синтез по умолчанию)."""

from __future__ import annotations

import io
import os
from pathlib import Path
import wave

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

from src.utils.config import resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


class SoundManager:
    """Управляет звуковыми эффектами через pygame.mixer с процедурным fallback."""

    def __init__(
        self,
        sounds_dir: str | Path = "assets/sounds",
        enabled: bool = True,
        volume: float = 0.65,
    ) -> None:
        self.sounds_dir = resolve_path(sounds_dir)
        self.enabled = enabled
        self.volume = float(np.clip(volume, 0.0, 1.0))
        self._ready = False
        self._sounds: dict[str, pygame.mixer.Sound] = {}

        self._init_mixer()
        if self._ready:
            self._preload_sounds()

    def _init_mixer(self) -> None:
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=512)
            self._ready = True
        except Exception as exc:
            logger.warning("Аудиоустройство недоступно, звук отключён: %s", exc)
            self._ready = False

    def _preload_sounds(self) -> None:
        sound_names = ("seal", "fireball", "clone_poof", "chidori", "sharingan")
        for name in sound_names:
            loaded = self._try_load_file(name)
            if loaded is None:
                loaded = self._synthesize_sound(name)
            if loaded is not None:
                loaded.set_volume(self.volume)
                self._sounds[name] = loaded

    def _try_load_file(self, name: str) -> pygame.mixer.Sound | None:
        for ext in (".wav", ".ogg", ".mp3"):
            candidate = self.sounds_dir / f"{name}{ext}"
            if candidate.exists():
                try:
                    return pygame.mixer.Sound(str(candidate))
                except Exception as exc:
                    logger.warning("Не удалось загрузить звук %s: %s", candidate, exc)
        return None

    def _synthesize_sound(self, name: str) -> pygame.mixer.Sound | None:
        """Генерирует процедурный звуковой эффект в памяти, если внешний WAV не положен в assets/sounds."""
        sr = 22050
        rng = np.random.default_rng(42)

        if name == "seal":
            # Короткий характерный щелчок сложенной печати
            dur = 0.11
            t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
            env = np.exp(-t * 38.0)
            sig = (0.65 * np.sin(2 * np.pi * 520.0 * t) + 0.35 * np.sin(2 * np.pi * 1040.0 * t)) * env
        elif name == "fireball":
            # Низкий нарастающий гул и выдох пламени
            dur = 0.85
            t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
            noise = rng.normal(0.0, 1.0, size=t.shape)
            # Простое скользящее усреднение для низкочастотного «рёва» огня
            kernel = np.ones(18, dtype=np.float64) / 18.0
            low_noise = np.convolve(noise, kernel, mode="same")
            env = np.minimum(1.0, t / 0.10) * np.exp(-t * 2.2)
            sweep = 0.35 * np.sin(2 * np.pi * (130.0 - 55.0 * t) * t)
            sig = (1.6 * low_noise + sweep) * env
        elif name == "clone_poof":
            # Хлопок дыма «пуф!» + короткий аккорд активации
            dur = 0.42
            t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
            noise = rng.normal(0.0, 1.0, size=t.shape)
            kernel = np.ones(9, dtype=np.float64) / 9.0
            puff = np.convolve(noise, kernel, mode="same") * np.exp(-t * 11.0)
            chime = (
                0.30 * np.sin(2 * np.pi * 587.3 * t)
                + 0.25 * np.sin(2 * np.pi * 880.0 * t)
            ) * np.exp(-t * 7.5)
            sig = puff + chime
        elif name == "sharingan":
            # Характерный звенящий импульс пробуждения Шарингана + низкий гул чакры
            dur = 0.78
            t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
            freq_mod = 980.0 - 260.0 * np.minimum(1.0, t / 0.45)
            ring = (
                0.55 * np.sin(2 * np.pi * freq_mod * t)
                + 0.30 * np.sin(2 * np.pi * (freq_mod * 1.5) * t)
            ) * np.exp(-t * 4.2)
            pulse = 0.45 * np.sin(2 * np.pi * 110.0 * t) * np.exp(-t * 5.5)
            sig = ring + pulse
        else:  # chidori
            # Высокочастотный треск молний и «щебет тысячи птиц»
            dur = 0.90
            t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
            chirp_freq = 1500.0 + 750.0 * np.sin(2 * np.pi * 19.0 * t)
            chirp = 0.45 * np.sin(2 * np.pi * chirp_freq * t / 3.0)
            crackle = (rng.uniform(-1.0, 1.0, size=t.shape) > 0.84).astype(np.float64) * rng.uniform(
                -0.8, 0.8, size=t.shape
            )
            env = np.minimum(1.0, t / 0.05) * np.exp(-t * 1.9)
            sig = (chirp + crackle) * env

        peak = float(np.max(np.abs(sig)))
        if peak > 1e-6:
            sig = sig / peak * 0.85
        pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        buf.seek(0)
        try:
            return pygame.mixer.Sound(file=buf)
        except Exception as exc:
            logger.warning("Не удалось создать синтезированный звук %s: %s", name, exc)
            return None

    def play(self, name: str) -> None:
        """Воспроизводит звук по ключу ('seal', 'fireball', 'clone_poof', 'chidori')."""
        if not self.enabled or not self._ready:
            return
        snd = self._sounds.get(name)
        if snd is None:
            snd = self._try_load_file(name)
            if snd is not None:
                snd.set_volume(self.volume)
                self._sounds[name] = snd
        if snd is not None:
            snd.play()

    def toggle_mute(self) -> bool:
        """Переключает звук вкл/выкл и возвращает новое состояние enabled."""
        self.enabled = not self.enabled
        return self.enabled

    def close(self) -> None:
        """Закрывает аудиомикшер."""
        if self._ready and pygame.mixer.get_init():
            pygame.mixer.stop()
            pygame.mixer.quit()
        self._ready = False
