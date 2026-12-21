"""Извлечение инвариантного к сдвигу и масштабу вектора признаков из точек рук."""

from __future__ import annotations

import numpy as np

from src.vision.hand_tracker import HandData

FINGER_TIPS = (4, 8, 12, 16, 20)
FINGER_JOINTS = (
    (1, 2, 3),    # большой палец
    (5, 6, 7),    # указательный
    (9, 10, 11),  # средний
    (13, 14, 15), # безымянный
    (17, 18, 19), # мизинец
)

SINGLE_HAND_DIM = 1 + 21 * 3 + 5 + 5 + 4  # 78 признаков на одну руку
INTER_HAND_DIM = 1 + 3 + 1 + 1 + 5 + 1    # 12 признаков взаимодействия рук
FEATURE_DIM = SINGLE_HAND_DIM * 2 + INTER_HAND_DIM  # 168 признаков всего


def _angle_between(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Возвращает нормированный угол ABC в диапазоне [0, 1] (рад / pi)."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_val = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.arccos(cos_val) / np.pi)


def order_hands(hands: list[HandData]) -> tuple[HandData | None, HandData | None]:
    """
    Упорядочивает руки в слоты (left_slot, right_slot).
    Если MediaPipe присвоил обеим рукам одинаковый handedness из-за перекрытия пальцев,
    сортирует их по координате X запястья, чтобы не терять вторую руку.
    """
    if not hands:
        return None, None

    if len(hands) == 1:
        h = hands[0]
        if h.handedness.lower() == "right":
            return None, h
        return h, None

    top_two = sorted(hands, key=lambda item: item.score, reverse=True)[:2]
    h0, h1 = top_two[0], top_two[1]
    if h0.handedness != h1.handedness:
        left = h0 if h0.handedness == "Left" else h1
        right = h1 if left is h0 else h0
        return left, right

    # Обе руки получили один label при скрещивании — раскладываем по X запястья
    if h0.landmarks[0][0] <= h1.landmarks[0][0]:
        return h0, h1
    return h1, h0


def _extract_single_hand(hand: HandData | None) -> tuple[np.ndarray, np.ndarray | None, float]:
    """
    Извлекает 78 признаков одной руки:
    [present(1), norm_xyz(63), tip_dists(5), finger_angles(5), adj_tip_dists(4)].
    Возвращает также массив исходных точек (21, 3) и масштаб ладони.
    """
    out = np.zeros(SINGLE_HAND_DIM, dtype=np.float32)
    if hand is None or len(hand.landmarks) != 21:
        return out, None, 1.0

    pts = np.asarray(hand.landmarks, dtype=np.float32)  # (21, 3)
    wrist = pts[0]
    palm_scale = float(np.linalg.norm(pts[9] - wrist))
    if palm_scale < 1e-4:
        palm_scale = 1e-4

    norm_pts = (pts - wrist) / palm_scale  # (21, 3)

    tip_dists = np.array(
        [np.linalg.norm(pts[idx] - wrist) / palm_scale for idx in FINGER_TIPS],
        dtype=np.float32,
    )
    angles = np.array(
        [_angle_between(pts[i], pts[j], pts[k]) for (i, j, k) in FINGER_JOINTS],
        dtype=np.float32,
    )
    adj_dists = np.array(
        [
            np.linalg.norm(pts[FINGER_TIPS[i]] - pts[FINGER_TIPS[i + 1]]) / palm_scale
            for i in range(len(FINGER_TIPS) - 1)
        ],
        dtype=np.float32,
    )

    out[0] = 1.0
    out[1:64] = norm_pts.reshape(-1)
    out[64:69] = tip_dists
    out[69:74] = angles
    out[74:78] = adj_dists
    return out, pts, palm_scale


def extract_features(hands: list[HandData]) -> np.ndarray:
    """
    Строит вектор из 168 признаков по списку найденных рук (0, 1 или 2 руки).
    """
    left_hand, right_hand = order_hands(hands)
    left_vec, left_pts, left_scale = _extract_single_hand(left_hand)
    right_vec, right_pts, right_scale = _extract_single_hand(right_hand)

    inter = np.zeros(INTER_HAND_DIM, dtype=np.float32)
    if left_pts is not None and right_pts is not None:
        avg_scale = max((left_scale + right_scale) * 0.5, 1e-4)
        inter[0] = 1.0
        rel_wrist = (right_pts[0] - left_pts[0]) / avg_scale
        inter[1:4] = rel_wrist
        inter[4] = float(np.linalg.norm(rel_wrist))
        inter[5] = float(np.linalg.norm(right_pts[9] - left_pts[9]) / avg_scale)

        for idx, tip_id in enumerate(FINGER_TIPS):
            inter[6 + idx] = float(
                np.linalg.norm(right_pts[tip_id] - left_pts[tip_id]) / avg_scale
            )

        # Косинус угла между направлениями указательных пальцев (важно для печати клонов)
        dir_l = left_pts[8] - left_pts[5]
        dir_r = right_pts[8] - right_pts[5]
        nl = float(np.linalg.norm(dir_l))
        nr = float(np.linalg.norm(dir_r))
        if nl > 1e-6 and nr > 1e-6:
            inter[11] = float(np.clip(np.dot(dir_l, dir_r) / (nl * nr), -1.0, 1.0))

    return np.concatenate([left_vec, right_vec, inter], axis=0)


def get_finger_extensions(hand: HandData) -> tuple[bool, bool, bool, bool, bool]:
    """
    Оценивает, выпрямлены ли пальцы (thumb, index, middle, ring, pinky).
    Используется в эвристическом fallback-классификаторе до обучения ML-модели.
    """
    pts = np.asarray(hand.landmarks, dtype=np.float32)
    wrist = pts[0]
    palm = max(float(np.linalg.norm(pts[9] - wrist)), 1e-4)

    # Большой палец: удаление кончика (4) от основания мизинца (17) относительно сустава (2)
    thumb_ext = np.linalg.norm(pts[4] - pts[17]) > np.linalg.norm(pts[2] - pts[17]) * 1.15

    # Остальные пальцы: кончик дальше от запястья, чем PIP-сустав, и угол разогнут
    ext_flags = [bool(thumb_ext)]
    pip_pairs = ((8, 6), (12, 10), (16, 14), (20, 18))
    for idx, (tip_i, pip_i) in enumerate(pip_pairs, start=1):
        dist_tip = float(np.linalg.norm(pts[tip_i] - wrist))
        dist_pip = float(np.linalg.norm(pts[pip_i] - wrist))
        angle = _angle_between(pts[FINGER_JOINTS[idx][0]], pts[FINGER_JOINTS[idx][1]], pts[FINGER_JOINTS[idx][2]])
        ext_flags.append(bool(dist_tip > dist_pip * 1.08 and angle > 0.62 and (dist_tip / palm) > 1.25))

    return (ext_flags[0], ext_flags[1], ext_flags[2], ext_flags[3], ext_flags[4])


def feature_names() -> list[str]:
    """Генерирует имена всех 168 колонок для сохранения в CSV."""
    names: list[str] = []
    for prefix in ("L", "R"):
        names.append(f"{prefix}_present")
        for lm_idx in range(21):
            for axis in ("x", "y", "z"):
                names.append(f"{prefix}_lm{lm_idx}_{axis}")
        for fname in ("thumb", "index", "middle", "ring", "pinky"):
            names.append(f"{prefix}_tip_dist_{fname}")
        for fname in ("thumb", "index", "middle", "ring", "pinky"):
            names.append(f"{prefix}_angle_{fname}")
        for pair in ("thumb_index", "index_middle", "middle_ring", "ring_pinky"):
            names.append(f"{prefix}_adj_{pair}")

    names.extend(
        [
            "both_present",
            "rel_wrist_x",
            "rel_wrist_y",
            "rel_wrist_z",
            "wrist_dist",
            "palm_dist",
            "tip_pair_thumb",
            "tip_pair_index",
            "tip_pair_middle",
            "tip_pair_ring",
            "tip_pair_pinky",
            "cos_index_dir",
        ]
    )
    return names
