"""
Обучение классификатора печатей (MLPClassifier vs RandomForestClassifier).
Запуск: python -m scripts.train_classifier
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.utils.config import resolve_path
from src.utils.logger import get_logger
from src.vision.features import FEATURE_DIM, feature_names

logger = get_logger("train_classifier")


def load_raw_dataset(raw_dir: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Читает все CSV из data/raw и объединяет их в матрицы X и y."""
    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"В папке {raw_dir} нет CSV-файлов. Сначала запустите: python -m scripts.collect_data"
        )

    rows_x: list[list[float]] = []
    rows_y: list[str] = []

    for csv_file in csv_files:
        with csv_file.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header:
                continue
            for line_num, row in enumerate(reader, start=2):
                if len(row) != FEATURE_DIM + 1:
                    logger.warning(
                        "Пропуск строки %s:%d (ожидалось %d колонок, получено %d)",
                        csv_file.name,
                        line_num,
                        FEATURE_DIM + 1,
                        len(row),
                    )
                    continue
                rows_y.append(row[0])
                rows_x.append([float(v) for v in row[1:]])

    if not rows_x:
        raise ValueError("Датасет пуст — запишите примеры хотя бы для 2 классов.")

    x_arr = np.asarray(rows_x, dtype=np.float32)
    y_arr = np.asarray(rows_y, dtype=str)
    classes = sorted(set(rows_y))
    if len(classes) < 2:
        raise ValueError(f"Для обучения нужно минимум 2 разных класса, найдено: {classes}")

    return x_arr, y_arr, classes


def save_processed_dataset(processed_path: Path, x_arr: np.ndarray, y_arr: np.ndarray) -> None:
    """Сохраняет объединённый датасет в data/processed/dataset.csv."""
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["label", *feature_names()]
    with processed_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        for lbl, vec in zip(y_arr, x_arr):
            writer.writerow([lbl, *[f"{float(v):.6f}" for v in vec]])


def build_candidates() -> dict[str, Pipeline]:
    return {
        "mlp": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        activation="relu",
                        max_iter=400,
                        early_stopping=True,
                        n_iter_no_change=15,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "rf": Pipeline(
            [
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=250,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                )
            ]
        ),
    }


def _try_save_confusion_plot(cm: np.ndarray, classes: list[str], out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Истинный класс")
    ax.set_title("Confusion Matrix — Naruto Hand Seals")

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("График матрицы ошибок сохранён в %s", out_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Обучение классификатора печатей Наруто.")
    parser.add_argument("--raw-dir", default="data/raw", help="Папка с сырыми CSV.")
    parser.add_argument(
        "--processed-out",
        default="data/processed/dataset.csv",
        help="Путь для сохранения объединённого датасета.",
    )
    parser.add_argument(
        "--model-out",
        default="models/seal_classifier.pkl",
        help="Куда сохранить обученную модель.",
    )
    parser.add_argument(
        "--model-type",
        choices=("auto", "mlp", "rf"),
        default="auto",
        help="Выбор архитектуры: auto (лучшая на валидации), mlp или rf.",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Доля тестовой выборки.")
    args = parser.parse_args(argv)

    try:
        x_arr, y_arr, classes = load_raw_dataset(resolve_path(args.raw_dir))
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    logger.info("Загружено %d примеров по %d классам: %s", len(y_arr), len(classes), classes)
    save_processed_dataset(resolve_path(args.processed_out), x_arr, y_arr)

    x_train, x_test, y_train, y_test = train_test_split(
        x_arr,
        y_arr,
        test_size=args.test_size,
        random_state=42,
        stratify=y_arr,
    )

    candidates = build_candidates()
    if args.model_type != "auto":
        candidates = {args.model_type: candidates[args.model_type]}

    best_name = ""
    best_pipe: Pipeline | None = None
    best_f1 = -1.0
    best_acc = 0.0
    best_preds: np.ndarray | None = None

    for name, pipe in candidates.items():
        logger.info("Обучение модели '%s'...", name.upper())
        pipe.fit(x_train, y_train)
        preds = pipe.predict(x_test)
        acc = float(accuracy_score(y_test, preds))
        macro_f1 = float(f1_score(y_test, preds, average="macro"))
        logger.info("Модель '%s': Accuracy = %.4f | Macro-F1 = %.4f", name.upper(), acc, macro_f1)
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_acc = acc
            best_name = name
            best_pipe = pipe
            best_preds = preds

    assert best_pipe is not None and best_preds is not None
    print("\n=== Лучшая модель:", best_name.upper(), f"(Accuracy: {best_acc:.2%}) ===")
    print(classification_report(y_test, best_preds, labels=classes, zero_division=0))

    cm = confusion_matrix(y_test, best_preds, labels=classes)
    print("Confusion Matrix (строки — истина, столбцы — предсказание):")
    print("Классы:", classes)
    print(cm)

    model_path = resolve_path(args.model_out)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best_pipe,
            "classes": list(best_pipe.classes_),
            "model_name": best_name,
            "accuracy": best_acc,
            "macro_f1": best_f1,
        },
        model_path,
    )
    logger.info("Модель сохранена в %s", model_path)

    _try_save_confusion_plot(cm, classes, resolve_path("docs/confusion_matrix.png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
