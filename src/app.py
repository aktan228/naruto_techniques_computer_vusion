"""Главный класс приложения App, объединяющий камеру, CV, классификатор, эффекты, звук и HUD."""

from __future__ import annotations

from typing import Any

import cv2

from src.audio.sound_manager import SoundManager
from src.capture.camera import Camera, CameraError
from src.effects.base_effect import EffectContext
from src.effects.effect_manager import EffectManager
from src.recognition.jutsu_matcher import JutsuDefinition, JutsuMatcher
from src.recognition.seal_classifier import SealClassifier
from src.recognition.smoother import PredictionSmoother
from src.ui.hud import HUD, HUDState
from src.utils.fps import FPSCounter
from src.utils.logger import get_logger
from src.vision.hand_tracker import HandTracker
from src.vision.segmentation import PersonSegmenter

logger = get_logger(__name__)


class App:
    """Координирует цикл реального времени Naruto Hand Seals CV."""

    def __init__(self, settings: dict[str, Any], jutsu_cfg: dict[str, Any]) -> None:
        self.settings = settings
        cam_cfg = settings.get("camera", {})
        vis_cfg = settings.get("vision", {})
        rec_cfg = settings.get("recognition", {})
        game_cfg = settings.get("gameplay", {})
        audio_cfg = settings.get("audio", {})
        ui_cfg = settings.get("ui", {})

        self.window_name = str(cam_cfg.get("window_name", "Naruto Hand Seals CV"))
        self.debug_skeleton = bool(game_cfg.get("debug_skeleton", False))
        self.training_mode = bool(game_cfg.get("training_mode", True))
        self.training_target_idx = 0

        self.camera = Camera(
            index=int(cam_cfg.get("index", 0)),
            width=int(cam_cfg.get("width", 640)),
            height=int(cam_cfg.get("height", 480)),
            fps=int(cam_cfg.get("fps", 30)),
            mirror=bool(cam_cfg.get("mirror", True)),
            threaded=bool(cam_cfg.get("threaded", True)),
        )

        self.hand_tracker = HandTracker(
            max_num_hands=int(vis_cfg.get("max_num_hands", 2)),
            min_detection_confidence=float(vis_cfg.get("min_detection_confidence", 0.65)),
            min_tracking_confidence=float(vis_cfg.get("min_tracking_confidence", 0.55)),
            model_complexity=int(vis_cfg.get("model_complexity", 1)),
            inference_scale=float(vis_cfg.get("inference_scale", 1.0)),
        )

        self.segmenter = PersonSegmenter(
            model_selection=int(vis_cfg.get("segmentation_model_selection", 1)),
            threshold=float(vis_cfg.get("segmentation_threshold", 0.55)),
        )

        self.classifier = SealClassifier(
            model_path=str(rec_cfg.get("model_path", "models/seal_classifier.pkl")),
            label_map_path=str(rec_cfg.get("label_map_path", "models/label_map.json")),
            allow_rule_fallback=bool(rec_cfg.get("allow_rule_fallback", True)),
        )

        self.smoother = PredictionSmoother(
            window_size=int(rec_cfg.get("window_size", 8)),
            min_consensus=int(rec_cfg.get("min_consensus", 5)),
            confidence_threshold=float(rec_cfg.get("confidence_threshold", 0.72)),
            hold_time_sec=float(rec_cfg.get("hold_time_sec", 0.28)),
        )

        easy_mode = bool(game_cfg.get("easy_mode", False))
        self.jutsu_matcher = JutsuMatcher.from_config(jutsu_cfg, easy_mode=easy_mode)

        self.effect_manager = EffectManager()
        self.sound_manager = SoundManager(
            sounds_dir=str(audio_cfg.get("sounds_dir", "assets/sounds")),
            enabled=bool(audio_cfg.get("enabled", True)),
            volume=float(audio_cfg.get("volume", 0.65)),
        )
        self.hud = HUD(
            classifier=self.classifier,
            seals_icons_dir=str(ui_cfg.get("seals_icons_dir", "assets/images/seals")),
            banner_duration_sec=float(ui_cfg.get("banner_duration_sec", 2.4)),
            show_fps=bool(ui_cfg.get("show_fps", True)),
        )
        self.fps_counter = FPSCounter(window_size=30)

    def _activate_jutsu(self, jutsu: JutsuDefinition) -> None:
        logger.info("Активирована техника: %s (%s)", jutsu.name, jutsu.title_ru)
        self.effect_manager.trigger(jutsu.effect, duration_sec=jutsu.duration_sec)
        self.sound_manager.play(jutsu.sound)
        self.hud.show_jutsu_banner(jutsu)

    def _handle_key(self, key: int) -> bool:
        """Обрабатывает нажатие клавиши. Возвращает False, если запрошен выход."""
        if key in (ord("q"), ord("Q"), 27):
            return False

        if key in (ord("d"), ord("D")):
            self.debug_skeleton = not self.debug_skeleton
            logger.info("Отрисовка скелета рук: %s", "ВКЛ" if self.debug_skeleton else "ВЫКЛ")
        elif key in (ord("r"), ord("R")):
            self.jutsu_matcher.reset()
            self.smoother.reset()
            logger.info("Цепочка печатей сброшена.")
        elif key in (ord("t"), ord("T")):
            self.training_mode = not self.training_mode
            logger.info("Режим тренировки: %s", "ВКЛ" if self.training_mode else "ВЫКЛ")
        elif key in (ord("n"), ord("N")):
            if self.jutsu_matcher.jutsu_list:
                self.training_target_idx = (self.training_target_idx + 1) % len(
                    self.jutsu_matcher.jutsu_list
                )
        elif key in (ord("e"), ord("E")):
            self.jutsu_matcher.easy_mode = not self.jutsu_matcher.easy_mode
            self.jutsu_matcher.reset()
            logger.info("Упрощённый режим (Easy Mode): %s", "ВКЛ" if self.jutsu_matcher.easy_mode else "ВЫКЛ")
        elif key in (ord("m"), ord("M")):
            enabled = self.sound_manager.toggle_mute()
            logger.info("Звук: %s", "ВКЛ" if enabled else "ВЫКЛ")
        elif 32 <= key <= 126:
            jutsu = self.jutsu_matcher.get_by_hotkey(chr(key))
            if jutsu is not None:
                self.jutsu_matcher.reset()
                self._activate_jutsu(jutsu)

        return True

    def run(self) -> int:
        """Запускает захват камеры и главный цикл обработки кадров."""
        window_created = False
        try:
            with self.camera as cam:
                logger.info("Камера успешно открыта. Запуск главного цикла '%s'...", self.window_name)
                while True:
                    fps = self.fps_counter.tick()
                    dt = self.fps_counter.dt

                    frame = cam.read()
                    h, w = frame.shape[:2]

                    hands = self.hand_tracker.process(frame)
                    pred = self.classifier.predict(hands)
                    smooth_out = self.smoother.update(pred.label, pred.confidence)

                    self.jutsu_matcher.check_timeout()

                    if smooth_out.committed_seal is not None:
                        logger.info(
                            "Засчитана печать: %s (%.2f)",
                            smooth_out.committed_seal,
                            smooth_out.stable_confidence,
                        )
                        self.sound_manager.play("seal")
                        matched = self.jutsu_matcher.push_seal(smooth_out.committed_seal)
                        if matched is not None:
                            self._activate_jutsu(matched)

                    person_mask = (
                        self.segmenter.get_mask(frame)
                        if self.effect_manager.needs_segmentation
                        else None
                    )

                    ctx = EffectContext(
                        hands=hands,
                        person_mask=person_mask,
                        frame_width=w,
                        frame_height=h,
                    )
                    self.effect_manager.update(dt, ctx)
                    frame = self.effect_manager.draw(frame, ctx)

                    if self.debug_skeleton and hands:
                        self.hand_tracker.draw_landmarks(frame, hands)

                    hint = (
                        self.jutsu_matcher.get_training_hint(self.training_target_idx)
                        if self.training_mode
                        else None
                    )
                    hud_state = HUDState(
                        fps=fps,
                        smoother=smooth_out,
                        prediction_source=pred.source,
                        buffer=self.jutsu_matcher.buffer,
                        buffer_time_left=self.jutsu_matcher.time_remaining(),
                        buffer_timeout=self.jutsu_matcher.sequence_timeout_sec,
                        training_mode=self.training_mode,
                        training_hint=hint,
                        easy_mode=self.jutsu_matcher.easy_mode,
                        debug_skeleton=self.debug_skeleton,
                        sound_enabled=self.sound_manager.enabled,
                    )
                    self.hud.draw(frame, hud_state)

                    cv2.imshow(self.window_name, frame)
                    window_created = True

                    key = cv2.waitKey(1) & 0xFF
                    if key != 255 and not self._handle_key(key):
                        break

                    if window_created and cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                        break

        except CameraError as exc:
            logger.error("Ошибка камеры: %s", exc)
            return 1
        except KeyboardInterrupt:
            logger.info("Остановка по Ctrl+C.")
        finally:
            self.hand_tracker.close()
            self.segmenter.close()
            self.sound_manager.close()
            cv2.destroyAllWindows()

        return 0
