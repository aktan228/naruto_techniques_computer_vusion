"""Тесты техники Шаринган: конфигурация, менеджер эффектов, CPU-рендер и EyeTracker."""

from __future__ import annotations

import unittest

import numpy as np

from src.effects.base_effect import EffectContext
from src.effects.effect_manager import EffectManager
from src.effects.sharingan import SharinganEffect
from src.recognition.jutsu_matcher import JutsuMatcher
from src.utils.config import load_jutsu_config
from src.vision.eye_tracker import EyeData, EyeTracker


class TestSharingan(unittest.TestCase):
    def test_jutsu_config_matches_sharingan_full_and_easy(self) -> None:
        cfg = load_jutsu_config("config/jutsu.yaml")

        matcher_full = JutsuMatcher.from_config(cfg, easy_mode=False)
        for seal in ("tiger", "horse", "bird"):
            self.assertIsNone(matcher_full.push_seal(seal, now=1.0))
        matched = matcher_full.push_seal("snake", now=1.5)
        self.assertIsNotNone(matched)
        assert matched is not None
        self.assertEqual(matched.id, "sharingan")

        matcher_easy = JutsuMatcher.from_config(cfg, easy_mode=True)
        self.assertIsNone(matcher_easy.push_seal("horse", now=1.0))
        self.assertIsNone(matcher_easy.push_seal("bird", now=1.4))
        matched_easy = matcher_easy.push_seal("snake", now=1.8)
        self.assertIsNotNone(matched_easy)
        assert matched_easy is not None
        self.assertEqual(matched_easy.id, "sharingan")

        by_hotkey = matcher_full.get_by_hotkey("7")
        self.assertIsNotNone(by_hotkey)
        assert by_hotkey is not None
        self.assertEqual(by_hotkey.effect, "sharingan")

    def test_effect_manager_sharingan_gpu_uniforms(self) -> None:
        mgr = EffectManager()
        self.assertFalse(mgr.needs_eyes)

        self.assertTrue(mgr.trigger("sharingan", duration_sec=4.0))
        self.assertTrue(mgr.needs_eyes)

        eyes = [EyeData(0.42, 0.38, 0.025), EyeData(0.58, 0.38, 0.025)]
        u = mgr.update_gpu(0.3, hands=[], eyes=eyes)
        self.assertGreater(u.sharingan_intensity, 0.9)
        self.assertAlmostEqual(u.eye_left[0], 0.42, places=4)
        self.assertAlmostEqual(u.eye_right[0], 0.58, places=4)

    def test_sharingan_cpu_draw_renders_red_iris(self) -> None:
        eff = SharinganEffect(duration_sec=3.0)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        eyes = [EyeData(0.40, 0.40, 0.05), EyeData(0.60, 0.40, 0.05)]
        ctx = EffectContext(hands=[], person_mask=None, frame_width=320, frame_height=240, eyes=eyes)

        eff.update(0.3, ctx)
        out = eff.draw(frame, ctx)
        self.assertEqual(out.shape, frame.shape)
        # В области глаза должен появиться выраженный красный канал (BGR -> индекс 2)
        self.assertGreater(int(out[:, :, 2].max()), 100)

    def test_eye_tracker_handles_empty_frame(self) -> None:
        tracker = EyeTracker()
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        self.assertEqual(tracker.process(blank), [])
        tracker.close()


if __name__ == "__main__":
    unittest.main()
