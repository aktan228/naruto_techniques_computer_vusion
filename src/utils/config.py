"""Утилиты загрузки YAML-конфигураций и разрешения путей проекта."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path) -> Path:
    """Возвращает абсолютный путь относительно корня проекта, если передан относительный."""
    p = Path(path)
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Читает YAML-файл и возвращает словарь."""
    config_path = resolve_path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Файл конфигурации не найден: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def load_settings(path: str | Path = "config/settings.yaml") -> dict[str, Any]:
    """Загружает основные настройки приложения."""
    return load_yaml(path)


def load_jutsu_config(path: str | Path = "config/jutsu.yaml") -> dict[str, Any]:
    """Загружает книгу техник (jutsu.yaml)."""
    return load_yaml(path)
