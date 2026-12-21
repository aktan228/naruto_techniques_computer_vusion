"""
Оценка сохранённой модели классификатора печатей на отложенной/внешней выборке.
Запуск: python -m scripts.evaluate
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from src.utils.config import resolve_path
from src.utils.logger import get_logger
from src.vision.features import FEATURE_DIM

logger = get_logger("evaluate")


def _load_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Файл датасета не найден: {csv_path}")

    xs: list[list[float]] = []
    ys: list[str] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) == FEATURE_DIM + 1:
                ys.append(row[0])
                xs.append([float(v) for v in row[1:]])

    if not xs:
        raise ValueError(f"В файле {csv_path} нет валидных строк с признаками.")
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=str)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Оценка качества модели seal_classifier.pkl.")
    parser.add_argument("--model", default="models/seal_classifier.pkl", help="Путь к .pkl модели.")
    parser.add_argument(
        "--dataset",
        default="data/processed/dataset.csv",
        help="CSV-файл для проверки.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Оценить на всём указанном CSV (по умолчанию берётся 20% stratified test split с random_state=42).",
    )
    args = parser.parse_args(argv)

    model_path = resolve_path(args.model)
    if not model_path.exists():
        logger.error("Модель %s не найдена. Сначала обучите её: python -m scripts.train_classifier", model_path)
        return 1

    try:
        x_all, y_all = _load_csv(resolve_path(args.dataset))
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    payload = joblib.load(model_path)
    model = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    classes = sorted(set(y_all.tolist()))

    if args.full:
        x_eval, y_eval = x_all, y_all
    else:
        _, x_eval, _, y_eval = train_test_split(
            x_all, y_all, test_size=0.2, random_state=42, stratify=y_all
        )

    preds = model.predict(x_eval)
    acc = float(accuracy_score(y_eval, preds))
    macro_f1 = float(f1_score(y_eval, preds, average="macro"))

    print(f"Примеров в оценке : {len(y_eval)}")
    print(f"Accuracy          : {acc:.4f} ({acc:.2%})")
    print(f"Macro-F1          : {macro_f1:.4f}")
    print("\nОтчёт по классам:")
    print(classification_report(y_eval, preds, labels=classes, zero_division=0))
    print("Матрица ошибок (Confusion Matrix):")
    print("Классы:", classes)
    print(confusion_matrix(y_eval, preds, labels=classes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
