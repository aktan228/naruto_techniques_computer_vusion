"""Классификатор печатей рук: обученная ML-модель (sklearn/joblib) + геометрический fallback."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.utils.config import resolve_path
from src.utils.logger import get_logger
from src.vision.features import extract_features, get_finger_extensions, order_hands
from src.vision.hand_tracker import HandData

logger = get_logger(__name__)


@dataclass
class PredictionResult:
    """Результат классификации одного кадра."""

    label: str
    confidence: float
    source: str  # "ml", "rules" или "empty"


class SealClassifier:
    """Загружает обученную модель печатей или использует геометрические правила до обучения."""

    def __init__(
        self,
        model_path: str | Path = "models/seal_classifier.pkl",
        label_map_path: str | Path = "models/label_map.json",
        allow_rule_fallback: bool = True,
    ) -> None:
        self.model_path = resolve_path(model_path)
        self.label_map_path = resolve_path(label_map_path)
        self.allow_rule_fallback = allow_rule_fallback

        self.model: Any = None
        self.classes: list[str] = ["none"]
        self.display_ru: dict[str, str] = {}
        self.short_ru: dict[str, str] = {}

        self._load_label_map()
        self._load_model()

    @property
    def is_ml_loaded(self) -> bool:
        """Возвращает True, если загружена обученная ML-модель."""
        return self.model is not None

    def _load_label_map(self) -> None:
        if not self.label_map_path.exists():
            return
        try:
            with self.label_map_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            self.classes = list(data.get("classes", self.classes))
            self.display_ru = dict(data.get("display_ru", {}))
            self.short_ru = dict(data.get("short_ru", {}))
        except Exception as exc:
            logger.warning("Не удалось прочитать label_map.json: %s", exc)

    def _load_model(self) -> None:
        if not self.model_path.exists():
            logger.info(
                "ML-модель %s не найдена — активен эвристический режим (rules fallback).",
                self.model_path.name,
            )
            return
        try:
            payload = joblib.load(self.model_path)
            if isinstance(payload, dict) and "model" in payload:
                self.model = payload["model"]
                if "classes" in payload:
                    self.classes = [str(c) for c in payload["classes"]]
            else:
                self.model = payload
                if hasattr(self.model, "classes_"):
                    self.classes = [str(c) for c in self.model.classes_]
            logger.info("Загружена ML-модель печатей: %s (%d классов)", self.model_path.name, len(self.classes))
        except Exception as exc:
            logger.error("Ошибка загрузки модели %s: %s", self.model_path, exc)
            self.model = None

    def get_display_name(self, label: str) -> str:
        """Человекочитаемое название печати для HUD."""
        return self.display_ru.get(label, label)

    def get_short_name(self, label: str) -> str:
        """Короткое название печати для ленты цепочки."""
        return self.short_ru.get(label, label)

    def predict(self, hands: list[HandData]) -> PredictionResult:
        """Классифицирует текущую комбинацию рук в кадре."""
        if not hands:
            return PredictionResult(label="none", confidence=1.0, source="empty")

        if self.model is not None:
            features = extract_features(hands).reshape(1, -1)
            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba(features)[0]
                best_idx = int(np.argmax(probs))
                conf = float(probs[best_idx])
                model_classes = (
                    [str(c) for c in self.model.classes_]
                    if hasattr(self.model, "classes_")
                    else self.classes
                )
                label = model_classes[best_idx] if best_idx < len(model_classes) else "none"
                return PredictionResult(label=label, confidence=conf, source="ml")

            pred = str(self.model.predict(features)[0])
            return PredictionResult(label=pred, confidence=0.9, source="ml")

        if self.allow_rule_fallback:
            return self._predict_heuristic(hands)

        return PredictionResult(label="none", confidence=0.0, source="empty")

    def _predict_heuristic(self, hands: list[HandData]) -> PredictionResult:
        """
        Геометрические правила для базовых печатей, чтобы приложение работало
        сразу «из коробки» ещё до сбора собственного CSV-датасета.
        """
        left, right = order_hands(hands)
        active_hands = [h for h in (left, right) if h is not None]
        if not active_hands:
            return PredictionResult("none", 1.0, "rules")

        if left is not None and right is not None:
            l_pts = np.asarray(left.landmarks, dtype=np.float32)
            r_pts = np.asarray(right.landmarks, dtype=np.float32)
            l_palm = max(float(np.linalg.norm(l_pts[9] - l_pts[0])), 1e-4)
            r_palm = max(float(np.linalg.norm(r_pts[9] - r_pts[0])), 1e-4)
            scale = (l_palm + r_palm) * 0.5

            palm_dist = float(np.linalg.norm(l_pts[9] - r_pts[9]) / scale)
            idx_tip_dist = float(np.linalg.norm(l_pts[8] - r_pts[8]) / scale)
            mid_tip_dist = float(np.linalg.norm(l_pts[12] - r_pts[12]) / scale)

            l_ext = get_finger_extensions(left)   # (thumb, idx, mid, ring, pinky)
            r_ext = get_finger_extensions(right)

            dir_l = l_pts[8] - l_pts[5]
            dir_r = r_pts[8] - r_pts[5]
            cos_idx = float(
                np.dot(dir_l, dir_r)
                / (max(float(np.linalg.norm(dir_l)), 1e-5) * max(float(np.linalg.norm(dir_r)), 1e-5))
            )

            # 1. Крест клонов (Kage Bunshin): указательные и средние выпрямлены и скрещены под углом
            if (
                l_ext[1] and l_ext[2] and r_ext[1] and r_ext[2]
                and not l_ext[3] and not r_ext[3]
                and palm_dist < 2.4
                and abs(cos_idx) < 0.65
            ):
                return PredictionResult("clone_cross", 0.90, "rules")

            # Руки сведены вместе (большинство классических печатей)
            if palm_dist < 1.85:
                # 2. Тигр: указательные и средние обеих рук подняты вверх и сведены, безымянные/мизинцы согнуты
                if (
                    l_ext[1] and l_ext[2] and r_ext[1] and r_ext[2]
                    and not l_ext[3] and not l_ext[4] and not r_ext[3] and not r_ext[4]
                    and idx_tip_dist < 0.9
                ):
                    return PredictionResult("tiger", 0.88, "rules")

                # 3. Баран: указательные и средние выпрямлены вертикально, руки чуть смещены по вертикали или большие пальцы вверх
                if (
                    l_ext[1] and l_ext[2] and r_ext[1] and r_ext[2]
                    and (l_ext[0] or r_ext[0])
                    and not l_ext[4] and not r_ext[4]
                ):
                    return PredictionResult("ram", 0.83, "rules")

                # 4. Лошадь: только указательные пальцы соприкасаются кончиками («домиком»)
                if (
                    l_ext[1] and r_ext[1]
                    and not l_ext[2] and not r_ext[2]
                    and not l_ext[3] and not r_ext[3]
                    and idx_tip_dist < 0.85
                ):
                    return PredictionResult("horse", 0.86, "rules")

                # 5. Птица: мизинцы и указательные/большие смыкаются, средние и безымянные согнуты
                if (
                    (l_ext[4] or r_ext[4])
                    and not l_ext[2] and not r_ext[2]
                    and not l_ext[3] and not r_ext[3]
                ):
                    return PredictionResult("bird", 0.84, "rules")

                # 6. Змея: все пальцы переплетены в плотный замок (все согнуты, ладони очень близко)
                if sum(l_ext[1:]) == 0 and sum(r_ext[1:]) == 0 and palm_dist < 1.25:
                    # Если запястья развёрнуты вниз (кончики ниже запястий по Y) — Кабан
                    if l_pts[9][1] > l_pts[0][1] + 0.04 and r_pts[9][1] > r_pts[0][1] + 0.04:
                        return PredictionResult("boar", 0.82, "rules")
                    return PredictionResult("snake", 0.85, "rules")

                # 7. Обезьяна: ладони плоские и наложены горизонтально (почти все пальцы прямые)
                if sum(l_ext[1:]) >= 3 and sum(r_ext[1:]) >= 3 and mid_tip_dist > 0.55:
                    return PredictionResult("monkey", 0.83, "rules")

                # 8. Бык / Заяц / Собака — асимметричные комбинации двух рук
                if sum(l_ext[1:]) >= 2 and sum(r_ext[1:]) == 0:
                    return PredictionResult("dog", 0.80, "rules")
                if (l_ext[1] and l_ext[2] and not r_ext[2]) or (r_ext[1] and r_ext[2] and not l_ext[2]):
                    return PredictionResult("ox", 0.80, "rules")
                if l_ext[4] and sum(r_ext[1:]) <= 1:
                    return PredictionResult("hare", 0.80, "rules")

        # Фолбэк для одной видимой руки (когда вторая перекрыта при переплетении пальцев)
        h = active_hands[0]
        thumb, idx, mid, ring, pinky = get_finger_extensions(h)
        pts = np.asarray(h.landmarks, dtype=np.float32)

        if idx and mid and not ring and not pinky:
            return PredictionResult("tiger", 0.78, "rules")
        if idx and not mid and not ring and pinky:
            return PredictionResult("bird", 0.78, "rules")
        if idx and not mid and not ring and not pinky:
            return PredictionResult("rat", 0.76, "rules")
        if not idx and not mid and not ring and pinky:
            return PredictionResult("hare", 0.76, "rules")
        if not idx and not mid and not ring and not pinky and not thumb:
            if pts[9][1] > pts[0][1] + 0.04:
                return PredictionResult("boar", 0.76, "rules")
            return PredictionResult("snake", 0.76, "rules")

        return PredictionResult("none", 0.85, "rules")
