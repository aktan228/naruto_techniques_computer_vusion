
"""Конечный автомат (FSM) для сопоставления цепочки печатей с книгой техник."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any


@dataclass
class JutsuDefinition:
    """Описание одной техники из jutsu.yaml."""

    id: str
    name: str
    title_ru: str
    sequence: list[str]
    easy_sequence: list[str]
    effect: str
    sound: str
    duration_sec: float = 3.5
    hotkey: str = ""
    clan: str = ""
    modes: list[str] = field(default_factory=list)

    def active_sequence(self, easy_mode: bool) -> list[str]:
        """Возвращает цепочку печатей с учётом упрощённого режима."""
        if easy_mode and self.easy_sequence:
            return self.easy_sequence
        return self.sequence


@dataclass
class TrainingHint:
    """Подсказка для режима тренировки в HUD."""

    jutsu: JutsuDefinition
    sequence: list[str]
    matched_steps: int
    next_seal: str | None


class JutsuMatcher:
    """Буфер печатей с таймаутом и проверкой активации техник."""

    def __init__(
        self,
        jutsu_list: list[JutsuDefinition],
        sequence_timeout_sec: float = 4.5,
        max_buffer_length: int = 8,
        easy_mode: bool = False,
    ) -> None:
        self.jutsu_list = jutsu_list
        self.sequence_timeout_sec = max(0.5, float(sequence_timeout_sec))
        self.max_buffer_length = max(2, int(max_buffer_length))
        self.easy_mode = easy_mode

        self._buffer: list[str] = []
        self._last_seal_time: float | None = None

    @classmethod
    def from_config(
        cls,
        cfg: dict[str, Any],
        easy_mode: bool = False,
    ) -> "JutsuMatcher":
        """Создаёт JutsuMatcher из словаря config/jutsu.yaml."""

        settings = cfg.get("settings", {})
        items: list[JutsuDefinition] = []

        for idx, raw in enumerate(cfg.get("jutsu", []), start=1):
            seq = [str(s) for s in raw.get("sequence", [])]

            easy_seq = [
                str(s) for s in raw.get("easy_sequence", [])
            ] or list(seq)

            effect_name = str(raw.get("effect", "fireball"))

            raw_modes = raw.get("modes", [])
            if isinstance(raw_modes, str):
                modes = [raw_modes]
            elif isinstance(raw_modes, list):
                modes = [str(mode) for mode in raw_modes]
            else:
                modes = []

            items.append(
                JutsuDefinition(
                    id=str(raw.get("id", f"jutsu_{idx}")),
                    name=str(raw.get("name", f"Jutsu {idx}")),
                    title_ru=str(
                        raw.get("title_ru", raw.get("name", f"Техника {idx}"))
                    ),
                    sequence=seq,
                    easy_sequence=easy_seq,
                    effect=effect_name,
                    sound=str(raw.get("sound", effect_name)),
                    duration_sec=float(raw.get("duration_sec", 3.5)),
                    hotkey=str(raw.get("hotkey", str(idx))),
                    clan=str(raw.get("clan", "")),
                    modes=modes,
                )
            )

        return cls(
            jutsu_list=items,
            sequence_timeout_sec=float(
                settings.get("sequence_timeout_sec", 4.5)
            ),
            max_buffer_length=int(
                settings.get("max_buffer_length", 8)
            ),
            easy_mode=easy_mode,
        )

    @property
    def buffer(self) -> list[str]:
        """Возвращает копию текущего буфера печатей."""
        return list(self._buffer)

    def time_remaining(self, now: float | None = None) -> float:
        """Сколько секунд осталось до сброса буфера."""

        if not self._buffer or self._last_seal_time is None:
            return 0.0

        ts = time.monotonic() if now is None else now

        return max(
            0.0,
            self.sequence_timeout_sec - (ts - self._last_seal_time),
        )

    def reset(self) -> None:
        """Очищает цепочку печатей."""
        self._buffer.clear()
        self._last_seal_time = None

    def check_timeout(self, now: float | None = None) -> bool:
        """Сбрасывает буфер, если вышло время ожидания."""

        if not self._buffer or self._last_seal_time is None:
            return False

        ts = time.monotonic() if now is None else now

        if ts - self._last_seal_time > self.sequence_timeout_sec:
            self.reset()
            return True

        return False

    def push_seal(
        self,
        seal: str,
        now: float | None = None,
    ) -> JutsuDefinition | None:
        """Добавляет печать и проверяет совпадение с техникой."""

        if not seal or seal == "none":
            return None

        ts = time.monotonic() if now is None else now
        self.check_timeout(ts)

        # Не засчитываем одинаковые печати подряд.
        if self._buffer and self._buffer[-1] == seal:
            self._last_seal_time = ts
            return None

        self._buffer.append(seal)

        if len(self._buffer) > self.max_buffer_length:
            self._buffer = self._buffer[-self.max_buffer_length:]

        self._last_seal_time = ts

        matched = self._find_match()

        if matched is not None:
            self.reset()

        return matched

    def _find_match(self) -> JutsuDefinition | None:
        """Ищет технику, последовательность которой совпала с буфером."""

        candidates: list[tuple[int, JutsuDefinition]] = []

        for jutsu in self.jutsu_list:
            seq = jutsu.active_sequence(self.easy_mode)

            if not seq or len(self._buffer) < len(seq):
                continue

            if self._buffer[-len(seq):] == seq:
                candidates.append((len(seq), jutsu))

        if not candidates:
            return None

        # При нескольких совпадениях выбираем самую длинную цепочку.
        candidates.sort(key=lambda pair: pair[0], reverse=True)

        return candidates[0][1]

    def get_by_hotkey(self, key_char: str) -> JutsuDefinition | None:
        """Находит технику по горячей клавише."""

        for jutsu in self.jutsu_list:
            if jutsu.hotkey == key_char:
                return jutsu

        return None

    def get_training_hint(
        self,
        target_index: int = 0,
    ) -> TrainingHint | None:
        """Возвращает прогресс выполнения выбранной техники."""

        if not self.jutsu_list:
            return None

        jutsu = self.jutsu_list[target_index % len(self.jutsu_list)]
        seq = jutsu.active_sequence(self.easy_mode)

        if not seq:
            return TrainingHint(
                jutsu=jutsu,
                sequence=[],
                matched_steps=0,
                next_seal=None,
            )

        matched_steps = 0
        max_k = min(len(self._buffer), len(seq))

        for k in range(max_k, 0, -1):
            if self._buffer[-k:] == seq[:k]:
                matched_steps = k
                break

        next_seal = (
            seq[matched_steps]
            if matched_steps < len(seq)
            else None
        )

        return TrainingHint(
            jutsu=jutsu,
            sequence=seq,
            matched_steps=matched_steps,
            next_seal=next_seal,
        )
