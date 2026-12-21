"""
Интерактивный сборщик датасета печатей рук с веб-камеры.
Запуск: python -m scripts.collect_data
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import time

import cv2

from src.capture.camera import Camera, CameraError
from src.ui.overlay import draw_panel, put_text_utf8
from src.utils.config import load_settings, resolve_path
from src.utils.logger import get_logger
from src.vision.features import extract_features, feature_names
from src.vision.hand_tracker import HandTracker

logger = get_logger("collect_data")


def _load_classes(label_map_path: Path) -> tuple[list[str], dict[str, str]]:
    if label_map_path.exists():
        with label_map_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return list(data["classes"]), dict(data.get("display_ru", {}))
    default_classes = [
        "none", "tiger", "ram", "snake", "bird", "dog",
        "boar", "horse", "monkey", "ox", "hare", "rat", "dragon", "clone_cross",
    ]
    return default_classes, {}


def _count_existing_rows(csv_path: Path) -> int:
    if not csv_path.exists():
        return 0
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return max(0, sum(1 for _ in f) - 1)


def _append_sample(csv_path: Path, label: str, vec: list[float], header: list[str]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(header)
        writer.writerow([label, *[f"{v:.6f}" for v in vec]])


def main() -> int:
    settings = load_settings()
    cam_cfg = settings.get("camera", {})
    vis_cfg = settings.get("vision", {})

    raw_dir = resolve_path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    classes, display_ru = _load_classes(resolve_path("models/label_map.json"))
    cols = ["label", *feature_names()]

    counts = {cls: _count_existing_rows(raw_dir / f"{cls}.csv") for cls in classes}
    cls_idx = 1 if len(classes) > 1 else 0  # начинаем с первой реальной печати
    auto_record = False
    last_record_ts = 0.0
    record_interval = 0.08  # ~12 примеров в секунду в авто-режиме
    win_name = "Naruto CV — Dataset Collector"

    tracker = HandTracker(
        max_num_hands=int(vis_cfg.get("max_num_hands", 2)),
        min_detection_confidence=float(vis_cfg.get("min_detection_confidence", 0.65)),
        min_tracking_confidence=float(vis_cfg.get("min_tracking_confidence", 0.55)),
    )

    try:
        with Camera(
            index=int(cam_cfg.get("index", 0)),
            width=int(cam_cfg.get("width", 640)),
            height=int(cam_cfg.get("height", 480)),
            mirror=bool(cam_cfg.get("mirror", True)),
            threaded=True,
        ) as cam:
            while True:
                frame = cam.read()
                h, w = frame.shape[:2]
                hands = tracker.process(frame)
                if hands:
                    tracker.draw_landmarks(frame, hands)

                current_label = classes[cls_idx]
                disp = display_ru.get(current_label, current_label)
                can_record = bool(hands) or current_label == "none"

                now = time.monotonic()
                recorded_this_frame = False
                if auto_record and can_record and (now - last_record_ts >= record_interval):
                    vec = extract_features(hands).tolist()
                    _append_sample(raw_dir / f"{current_label}.csv", current_label, vec, cols)
                    counts[current_label] += 1
                    last_record_ts = now
                    recorded_this_frame = True

                # Отрисовка панели состояния сборщика
                border = (60, 80, 255) if auto_record else (85, 165, 245)
                draw_panel(frame, 12, 12, w - 12, 112, bg_bgr=(18, 20, 28), alpha=0.76, border_bgr=border)
                put_text_utf8(
                    frame,
                    f"Класс [{cls_idx + 1}/{len(classes)}]: {current_label} — {disp}",
                    (22, 18),
                    size=19,
                    color_bgr=(90, 215, 255),
                )
                put_text_utf8(
                    frame,
                    f"Записано примеров: {counts[current_label]}  (рекомендуется 300–500)",
                    (22, 48),
                    size=15,
                    color_bgr=(225, 230, 240),
                )

                status_txt = (
                    "● АВТОЗАПИСЬ ВКЛЮЧЕНА"
                    if auto_record
                    else ("Руки в кадре — готово к записи" if can_record else "Покажите руки в кадре!")
                )
                status_col = (
                    (80, 110, 255)
                    if auto_record or recorded_this_frame
                    else ((110, 240, 140) if can_record else (90, 150, 255))
                )
                put_text_utf8(frame, status_txt, (22, 78), size=15, color_bgr=status_col)

                draw_panel(frame, 0, h - 30, w, h, bg_bgr=(10, 12, 16), alpha=0.84, border_bgr=None)
                put_text_utf8(
                    frame,
                    "[A / D] Сменить класс   [SPACE] +1 кадр   [C] Автозапись ВКЛ/ВЫКЛ   [Q] Выход",
                    (w // 2, h - 25),
                    size=13,
                    color_bgr=(195, 200, 215),
                    outline=False,
                    center_x=True,
                )

                cv2.imshow(win_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("d"), ord("D"), ord("]"), ord(".")):
                    auto_record = False
                    cls_idx = (cls_idx + 1) % len(classes)
                elif key in (ord("a"), ord("A"), ord("["), ord(",")):
                    auto_record = False
                    cls_idx = (cls_idx - 1) % len(classes)
                elif key in (ord("c"), ord("C")):
                    auto_record = not auto_record
                elif key == ord(" ") and can_record:
                    vec = extract_features(hands).tolist()
                    _append_sample(raw_dir / f"{current_label}.csv", current_label, vec, cols)
                    counts[current_label] += 1

    except CameraError as exc:
        logger.error("%s", exc)
        return 1
    finally:
        tracker.close()
        cv2.destroyAllWindows()

    logger.info("Сбор завершён. Итоговые объёмы по классам: %s", counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
