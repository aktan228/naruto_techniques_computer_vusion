"""Точка входа приложения: python -m src.main."""

from __future__ import annotations

import argparse
import sys

from src.app import App
from src.utils.config import load_jutsu_config, load_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Naruto Hand Seals CV — GPU-ускоренное распознавание печатей и визуализация техник."
    )
    parser.add_argument(
        "--settings",
        default="config/settings.yaml",
        help="Путь к файлу основных настроек (по умолчанию config/settings.yaml).",
    )
    parser.add_argument(
        "--jutsu",
        default="config/jutsu.yaml",
        help="Путь к книге техник (по умолчанию config/jutsu.yaml).",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Переопределить индекс веб-камеры (0, 1, ...).",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="Целевой FPS GPU-рендера (0 — без лимита).",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Отключить OpenGL GPU-рендерер и запустить через окно OpenCV.",
    )
    parser.add_argument(
        "--easy",
        action="store_true",
        help="Запустить сразу в упрощённом режиме коротких цепочек (Easy Mode).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Включить отображение скелета рук при старте.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        settings = load_settings(args.settings)
        jutsu_cfg = load_jutsu_config(args.jutsu)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1

    if args.camera is not None:
        settings.setdefault("camera", {})["index"] = args.camera
    if args.fps is not None:
        settings.setdefault("gpu", {})["target_fps"] = args.fps
    if args.cpu:
        settings.setdefault("gpu", {})["enabled"] = False
    if args.easy:
        settings.setdefault("gameplay", {})["easy_mode"] = True
    if args.debug:
        settings.setdefault("gameplay", {})["debug_skeleton"] = True

    app = App(settings=settings, jutsu_cfg=jutsu_cfg)
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
