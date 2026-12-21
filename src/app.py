"""Главный класс App: асинхронный поток CV + GPU OpenGL 3.3 рендеринг на 120–240+ FPS."""

from __future__ import annotations

from typing import Any

import cv2

from src.audio.sound_manager import SoundManager
from src.capture.camera import Camera, CameraError
from src.effects.base_effect import EffectContext
from src.effects.effect_manager import EffectManager
from src.recognition.jutsu_matcher import JutsuDefinition, JutsuMatcher
from src.recognition.seal_classifier import SealClassifier
from src.recognition.smoother import PredictionSmoother, SmootherOutput
from src.ui.hud import HUD, HUDState
from src.utils.fps import FPSCounter
from src.utils.logger import get_logger
from src.vision.async_pipeline import AsyncVisionPipeline
from src.vision.eye_tracker import EyeTracker
from src.vision.hand_tracker import HandTracker
from src.vision.segmentation import PersonSegmenter

logger = get_logger(__name__)


class App:
    """Координирует многопоточный захват камеры, фоновый CV и GPU-рендер на GLSL-шейдерах."""

    def __init__(self, settings: dict[str, Any], jutsu_cfg: dict[str, Any]) -> None:
        self.settings = settings
        cam_cfg = settings.get("camera", {})
        gpu_cfg = settings.get("gpu", {})
        vis_cfg = settings.get("vision", {})
        rec_cfg = settings.get("recognition", {})
        game_cfg = settings.get("gameplay", {})
        audio_cfg = settings.get("audio", {})
        ui_cfg = settings.get("ui", {})

        self.cam_width = int(cam_cfg.get("width", 1280))
        self.cam_height = int(cam_cfg.get("height", 720))
        self.window_name = str(cam_cfg.get("window_name", "Naruto Hand Seals CV"))

        self.use_gpu = bool(gpu_cfg.get("enabled", True))
        self.target_render_fps = int(gpu_cfg.get("target_fps", 120))
        self.vsync = bool(gpu_cfg.get("vsync", False))

        self.debug_skeleton = bool(game_cfg.get("debug_skeleton", False))
        self.training_mode = bool(game_cfg.get("training_mode", True))
        self.training_target_idx = 0

        self.camera = Camera(
            index=int(cam_cfg.get("index", 0)),
            width=self.cam_width,
            height=self.cam_height,
            fps=int(cam_cfg.get("fps", 60)),
            mirror=bool(cam_cfg.get("mirror", True)),
            threaded=bool(cam_cfg.get("threaded", True)),
        )

        hand_tracker = HandTracker(
            max_num_hands=int(vis_cfg.get("max_num_hands", 2)),
            min_detection_confidence=float(vis_cfg.get("min_detection_confidence", 0.60)),
            min_tracking_confidence=float(vis_cfg.get("min_tracking_confidence", 0.50)),
            model_complexity=int(vis_cfg.get("model_complexity", 0)),
            inference_scale=float(vis_cfg.get("inference_scale", 0.45)),
            max_inference_width=int(vis_cfg.get("max_inference_width", 480)),
        )

        segmenter = PersonSegmenter(
            model_selection=int(vis_cfg.get("segmentation_model_selection", 1)),
            threshold=float(vis_cfg.get("segmentation_threshold", 0.55)),
        )

        self.classifier = SealClassifier(
            model_path=str(rec_cfg.get("model_path", "models/seal_classifier.pkl")),
            label_map_path=str(rec_cfg.get("label_map_path", "models/label_map.json")),
            allow_rule_fallback=bool(rec_cfg.get("allow_rule_fallback", True)),
        )

        eye_tracker = EyeTracker(
            max_inference_width=int(vis_cfg.get("max_inference_width", 480)),
        )

        self.vision_pipeline = AsyncVisionPipeline(
            hand_tracker=hand_tracker,
            segmenter=segmenter,
            classifier=self.classifier,
            eye_tracker=eye_tracker,
        )

        self.smoother = PredictionSmoother(
            window_size=int(rec_cfg.get("window_size", 6)),
            min_consensus=int(rec_cfg.get("min_consensus", 4)),
            confidence_threshold=float(rec_cfg.get("confidence_threshold", 0.72)),
            hold_time_sec=float(rec_cfg.get("hold_time_sec", 0.25)),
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
            gpu_hud_refresh_hz=float(ui_cfg.get("hud_refresh_hz", 30.0)),
        )
        self.fps_counter = FPSCounter(window_size=45)

    def _activate_jutsu(self, jutsu: JutsuDefinition) -> None:
        logger.info("Активирована техника: %s (%s)", jutsu.name, jutsu.title_ru)
        self.effect_manager.trigger(jutsu.effect, duration_sec=jutsu.duration_sec)
        self.sound_manager.play(jutsu.sound)
        self.hud.show_jutsu_banner(jutsu, self.jutsu_matcher.easy_mode)

    def _handle_key(self, key: int) -> bool:
        """Обрабатывает нажатие клавиши. Возвращает False при запросе выхода."""
        if key in (ord("q"), ord("Q"), 27):
            return False

        if key in (ord("d"), ord("D")):
            self.debug_skeleton = not self.debug_skeleton
            self.hud.mark_dirty()
            logger.info("Отрисовка скелета рук: %s", "ВКЛ" if self.debug_skeleton else "ВЫКЛ")
        elif key in (ord("r"), ord("R")):
            self.jutsu_matcher.reset()
            self.smoother.reset()
            self.effect_manager.clear()
            self.hud.mark_dirty()
            logger.info("Цепочка печатей и эффекты сброшены.")
        elif key in (ord("t"), ord("T")):
            self.training_mode = not self.training_mode
            self.hud.mark_dirty()
            logger.info("Режим тренировки: %s", "ВКЛ" if self.training_mode else "ВЫКЛ")
        elif key in (ord("n"), ord("N")):
            if self.jutsu_matcher.jutsu_list:
                self.training_target_idx = (self.training_target_idx + 1) % len(
                    self.jutsu_matcher.jutsu_list
                )
                self.hud.mark_dirty()
        elif key in (ord("e"), ord("E")):
            self.jutsu_matcher.easy_mode = not self.jutsu_matcher.easy_mode
            self.jutsu_matcher.reset()
            self.hud.mark_dirty()
            logger.info(
                "Упрощённый режим (Easy Mode): %s",
                "ВКЛ" if self.jutsu_matcher.easy_mode else "ВЫКЛ",
            )
        elif key in (ord("m"), ord("M")):
            enabled = self.sound_manager.toggle_mute()
            self.hud.mark_dirty()
            logger.info("Звук: %s", "ВКЛ" if enabled else "ВЫКЛ")
        elif 32 <= key <= 126:
            jutsu = self.jutsu_matcher.get_by_hotkey(chr(key))
            if jutsu is not None:
                self.jutsu_matcher.reset()
                self._activate_jutsu(jutsu)

        return True

    def _update_recognition(
        self,
        snap_frame_id: int,
        last_cv_frame_id: int,
        label: str,
        conf: float,
        prev_smooth: SmootherOutput,
    ) -> tuple[int, SmootherOutput]:
        """Обновляет сглаживатель ровно один раз на каждый новый обработанный CV-кадр."""
        if snap_frame_id == 0 or snap_frame_id == last_cv_frame_id:
            # Даже между кадрами CV плавно дотягиваем таймер удержания активного кандидата
            if prev_smooth.stable_label != "none" and prev_smooth.hold_progress < 1.0:
                smooth_out = self.smoother.update(
                    prev_smooth.stable_label, prev_smooth.stable_confidence
                )
            else:
                return last_cv_frame_id, prev_smooth
        else:
            last_cv_frame_id = snap_frame_id
            smooth_out = self.smoother.update(label, conf)

        if self.jutsu_matcher.check_timeout():
            self.hud.mark_dirty()

        if smooth_out.committed_seal is not None:
            logger.info(
                "Засчитана печать: %s (%.2f)",
                smooth_out.committed_seal,
                smooth_out.stable_confidence,
            )
            self.sound_manager.play("seal")
            self.hud.mark_dirty()
            matched = self.jutsu_matcher.push_seal(smooth_out.committed_seal)
            if matched is not None:
                self._activate_jutsu(matched)

        return last_cv_frame_id, smooth_out

    def run(self) -> int:
        """Запускает захват камеры, фоновый поток CV и GPU-рендер (с CPU fallback)."""
        gpu_renderer = None
        if self.use_gpu:
            try:
                from src.ui.gpu_renderer import GPURenderer

                gpu_renderer = GPURenderer(
                    width=self.cam_width,
                    height=self.cam_height,
                    window_name=f"{self.window_name} [GPU]",
                    vsync=self.vsync,
                    target_fps=self.target_render_fps,
                )
            except Exception as exc:
                logger.warning("Не удалось инициализировать OpenGL GPU-рендерер, откат на OpenCV: %s", exc)
                gpu_renderer = None

        last_cv_frame_id = -1
        smooth_out = SmootherOutput("none", 1.0, "none", 0.0, 0.0, None)

        try:
            with self.camera as cam:
                self.vision_pipeline.start()
                logger.info(
                    "Старт главного цикла (%s, целевой FPS: %s)",
                    f"GPU: {gpu_renderer.gpu_name}" if gpu_renderer else "CPU OpenCV",
                    self.target_render_fps if self.target_render_fps > 0 else "UNCAPPED",
                )

                if gpu_renderer is not None:
                    while True:
                        fps = self.fps_counter.tick()
                        dt = self.fps_counter.dt

                        running, keys = gpu_renderer.poll_keys()
                        if not running:
                            break
                        quit_requested = False
                        for k in keys:
                            if not self._handle_key(k):
                                quit_requested = True
                                break
                        if quit_requested:
                            break

                        frame_id, frame_bgr = cam.read_latest()
                        h, w = frame_bgr.shape[:2]

                        self.vision_pipeline.submit(
                            frame_id,
                            frame_bgr,
                            need_segmentation=self.effect_manager.needs_segmentation,
                            need_eyes=self.effect_manager.needs_eyes,
                        )
                        snap = self.vision_pipeline.get_snapshot()

                        last_cv_frame_id, smooth_out = self._update_recognition(
                            snap.frame_id,
                            last_cv_frame_id,
                            snap.prediction.label,
                            snap.prediction.confidence,
                            smooth_out,
                        )

                        uniforms = self.effect_manager.update_gpu(dt, snap.hands, snap.eyes)

                        hint = (
                            self.jutsu_matcher.get_training_hint(self.training_target_idx)
                            if self.training_mode
                            else None
                        )
                        hud_state = HUDState(
                            fps=fps,
                            cv_fps=snap.cv_fps,
                            gpu_name=gpu_renderer.gpu_name,
                            smoother=smooth_out,
                            prediction_source=snap.prediction.source,
                            buffer=self.jutsu_matcher.buffer,
                            buffer_time_left=self.jutsu_matcher.time_remaining(),
                            buffer_timeout=self.jutsu_matcher.sequence_timeout_sec,
                            training_mode=self.training_mode,
                            training_hint=hint,
                            easy_mode=self.jutsu_matcher.easy_mode,
                            debug_skeleton=self.debug_skeleton,
                            sound_enabled=self.sound_manager.enabled,
                            hands=snap.hands,
                        )
                        hud_bgra, hud_updated = self.hud.render_gpu_layer(w, h, hud_state)
                        gpu_renderer.render_frame(
                            frame_id=frame_id,
                            frame_bgr=frame_bgr,
                            mask_u8=snap.mask_u8,
                            hud_bgra=hud_bgra,
                            hud_updated=hud_updated,
                            uniforms=uniforms,
                        )
                else:
                    # Fallback на классическое окно OpenCV (--cpu)
                    window_created = False
                    while True:
                        fps = self.fps_counter.tick()
                        dt = self.fps_counter.dt

                        frame_id, raw_frame = cam.read_latest()
                        frame = raw_frame.copy()
                        h, w = frame.shape[:2]

                        self.vision_pipeline.submit(
                            frame_id,
                            raw_frame,
                            need_segmentation=self.effect_manager.needs_segmentation,
                            need_eyes=self.effect_manager.needs_eyes,
                        )
                        snap = self.vision_pipeline.get_snapshot()

                        last_cv_frame_id, smooth_out = self._update_recognition(
                            snap.frame_id,
                            last_cv_frame_id,
                            snap.prediction.label,
                            snap.prediction.confidence,
                            smooth_out,
                        )

                        person_mask = None
                        if snap.mask_u8 is not None and self.effect_manager.needs_segmentation:
                            person_mask = (
                                cv2.resize(snap.mask_u8, (w, h), interpolation=cv2.INTER_LINEAR).astype(
                                    "float32"
                                )
                                / 255.0
                            )

                        ctx = EffectContext(
                            hands=snap.hands,
                            person_mask=person_mask,
                            frame_width=w,
                            frame_height=h,
                            eyes=snap.eyes,
                        )
                        self.effect_manager.update(dt, ctx)
                        frame = self.effect_manager.draw(frame, ctx)

                        if self.debug_skeleton and snap.hands:
                            self.vision_pipeline.hand_tracker.draw_landmarks(frame, snap.hands)

                        hint = (
                            self.jutsu_matcher.get_training_hint(self.training_target_idx)
                            if self.training_mode
                            else None
                        )
                        hud_state = HUDState(
                            fps=fps,
                            cv_fps=snap.cv_fps,
                            gpu_name="CPU OpenCV",
                            smoother=smooth_out,
                            prediction_source=snap.prediction.source,
                            buffer=self.jutsu_matcher.buffer,
                            buffer_time_left=self.jutsu_matcher.time_remaining(),
                            buffer_timeout=self.jutsu_matcher.sequence_timeout_sec,
                            training_mode=self.training_mode,
                            training_hint=hint,
                            easy_mode=self.jutsu_matcher.easy_mode,
                            debug_skeleton=self.debug_skeleton,
                            sound_enabled=self.sound_manager.enabled,
                            hands=snap.hands,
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
            self.vision_pipeline.stop()
            if gpu_renderer is not None:
                gpu_renderer.close()
            self.sound_manager.close()
            cv2.destroyAllWindows()

        return 0
