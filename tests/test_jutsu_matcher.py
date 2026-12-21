"""Тесты конечного автомата сопоставления техник JutsuMatcher."""

from __future__ import annotations

import unittest

from src.recognition.jutsu_matcher import JutsuDefinition, JutsuMatcher


def _sample_matcher(easy_mode: bool = False) -> JutsuMatcher:
    jutsu = [
        JutsuDefinition(
            id="fireball",
            name="Katon: Goukakyuu no Jutsu",
            title_ru="Огненный шар",
            sequence=["snake", "ram", "monkey", "boar", "horse", "tiger"],
            easy_sequence=["ram", "tiger"],
            effect="fireball",
            sound="fireball",
        ),
        JutsuDefinition(
            id="chidori",
            name="Chidori",
            title_ru="Чидори",
            sequence=["ox", "hare", "monkey"],
            easy_sequence=["bird", "monkey"],
            effect="chidori",
            sound="chidori",
        ),
    ]
    return JutsuMatcher(jutsu_list=jutsu, sequence_timeout_sec=3.0, easy_mode=easy_mode)


class TestJutsuMatcher(unittest.TestCase):
    def test_amaterasu_matches_configured_full_sequence(self) -> None:
        matcher = JutsuMatcher.from_config(
            {
                "jutsu": [
                    {
                        "id": "amaterasu",
                        "sequence": ["horse", "tiger"],
                        "easy_sequence": ["tiger"],
                    }
                ]
            }
        )
        self.assertIsNone(matcher.push_seal("horse", now=1.0))
        matched = matcher.push_seal("tiger", now=1.5)
        self.assertIsNotNone(matched)
        assert matched is not None
        self.assertEqual(matched.id, "amaterasu")

    def test_amaterasu_matches_tiger_in_easy_mode(self) -> None:
        matcher = JutsuMatcher.from_config(
            {
                "jutsu": [
                    {
                        "id": "amaterasu",
                        "sequence": ["horse", "tiger"],
                        "easy_sequence": ["tiger"],
                    }
                ]
            },
            easy_mode=True,
        )
        matched = matcher.push_seal("tiger", now=1.0)
        self.assertIsNotNone(matched)
        assert matched is not None
        self.assertEqual(matched.id, "amaterasu")

    def test_easy_fireball_sequence_wins_over_amaterasu_single_seal(self) -> None:
        matcher = JutsuMatcher.from_config(
            {
                "jutsu": [
                    {
                        "id": "fireball",
                        "sequence": ["snake", "ram", "monkey", "boar", "horse", "tiger"],
                        "easy_sequence": ["ram", "tiger"],
                    },
                    {
                        "id": "amaterasu",
                        "sequence": ["horse", "tiger"],
                        "easy_sequence": ["tiger"],
                    },
                ]
            },
            easy_mode=True,
        )
        self.assertIsNone(matcher.push_seal("ram", now=1.0))
        matched = matcher.push_seal("tiger", now=1.5)
        self.assertIsNotNone(matched)
        assert matched is not None
        self.assertEqual(matched.id, "fireball")

    def test_ignores_none_and_consecutive_duplicates(self) -> None:
        m = _sample_matcher()
        self.assertIsNone(m.push_seal("none", now=1.0))
        self.assertIsNone(m.push_seal("ox", now=1.1))
        self.assertIsNone(m.push_seal("ox", now=1.4))
        self.assertEqual(m.buffer, ["ox"])

    def test_matches_full_sequence_and_clears_buffer(self) -> None:
        m = _sample_matcher()
        self.assertIsNone(m.push_seal("ox", now=1.0))
        self.assertIsNone(m.push_seal("hare", now=2.0))
        matched = m.push_seal("monkey", now=2.8)
        self.assertIsNotNone(matched)
        assert matched is not None
        self.assertEqual(matched.id, "chidori")
        self.assertEqual(m.buffer, [])

    def test_timeout_resets_stale_buffer(self) -> None:
        m = _sample_matcher()
        m.push_seal("ox", now=0.0)
        m.push_seal("hare", now=1.0)
        # Прошло больше 3.0 сек — буфер должен сброситься
        matched = m.push_seal("monkey", now=5.0)
        self.assertIsNone(matched)
        self.assertEqual(m.buffer, ["monkey"])

    def test_easy_mode_uses_short_sequence(self) -> None:
        m = _sample_matcher(easy_mode=True)
        self.assertIsNone(m.push_seal("ram", now=1.0))
        matched = m.push_seal("tiger", now=1.8)
        self.assertIsNotNone(matched)
        assert matched is not None
        self.assertEqual(matched.id, "fireball")

    def test_training_hint_tracks_progress(self) -> None:
        m = _sample_matcher(easy_mode=False)
        m.push_seal("ox", now=1.0)
        hint = m.get_training_hint(target_index=1)
        assert hint is not None
        self.assertEqual(hint.matched_steps, 1)
        self.assertEqual(hint.next_seal, "hare")


if __name__ == "__main__":
    unittest.main()
