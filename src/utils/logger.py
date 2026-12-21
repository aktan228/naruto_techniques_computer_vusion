"""Настройка единого логгера приложения."""

from __future__ import annotations

import logging
import sys


def get_logger(name: str = "naruto_cv", level: int = logging.INFO) -> logging.Logger:
    """Возвращает настроенный логгер с выводом в stdout."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger
