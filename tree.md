naruto-cv/
├── README.md                  # описание, установка, запуск, список печатей и техник
├── requirements.txt           # зависимости
├── .gitignore                 # venv/, __pycache__/, data/raw/, *.pkl (по желанию)
├── config/
│   ├── settings.yaml          # камера, разрешение, пороги уверенности, размер буфера
│   └── jutsu.yaml             # «книга техник»: имя → последовательность печатей → эффект
│
├── assets/
│   ├── images/
│   │   ├── seals/             # картинки-подсказки печатей для HUD (tiger.png, ram.png…)
│   │   ├── fire/              # спрайты огня
│   │   ├── smoke/             # дым «пуф» для клонов
│   │   └── lightning/         # спрайты чидори
│   ├── sounds/                # fireball.wav, clone_poof.wav, chidori.wav
│   └── fonts/                 # шрифт для HUD (опционально)
│
├── data/
│   ├── raw/                   # сырые записанные landmarks (csv по каждой печати)
│   ├── processed/             # объединённый нормализованный датасет
│   └── README.md              # как собирали данные
│
├── models/
│   ├── seal_classifier.pkl    # обученная модель
│   └── label_map.json         # индекс → название печати
│
├── notebooks/
│   └── 01_eda_and_training.ipynb  # анализ данных, графики, confusion matrix (для отчёта)
│
├── scripts/
│   ├── collect_data.py        # запись датасета: нажал клавишу → пишем точки с меткой
│   ├── train_classifier.py    # обучение + сохранение модели + метрики
│   └── evaluate.py            # оценка на тестовой выборке
│
├── src/
│   ├── __init__.py
│   ├── main.py                # точка входа, главный цикл
│   ├── app.py                 # класс App: связывает все модули
│   │
│   ├── capture/
│   │   └── camera.py          # потоковый захват кадров (отдельный поток)
│   │
│   ├── vision/
│   │   ├── hand_tracker.py    # обёртка над MediaPipe Hands
│   │   ├── segmentation.py    # обёртка над Selfie Segmentation (маска человека)
│   │   └── features.py        # нормализация точек → вектор признаков
│   │
│   ├── recognition/
│   │   ├── seal_classifier.py # загрузка модели, predict + confidence
│   │   ├── smoother.py        # сглаживание по N кадрам, порог, debounce
│   │   └── jutsu_matcher.py   # FSM: буфер печатей → техника
│   │
│   ├── effects/
│   │   ├── base_effect.py     # абстрактный класс Effect (update, draw, is_finished)
│   │   ├── effect_manager.py  # список активных эффектов, запуск/удаление
│   │   ├── fireball.py        # Катон: Гокакю но Дзюцу — частицы огня изо рта/рук
│   │   ├── shadow_clone.py    # Кагэ Бunshin — копии вырезанного себя по бокам + дым
│   │   ├── chidori.py         # молнии вокруг руки
│   │   └── particles.py       # общая система частиц
│   │
│   ├── ui/
│   │   ├── hud.py             # текущая печать, буфер, название техники, FPS
│   │   └── overlay.py         # альфа-наложение PNG, утилиты рисования
│   │
│   ├── audio/
│   │   └── sound_manager.py   # проигрывание звуков
│   │
│   └── utils/
│       ├── config.py          # загрузка yaml
│       ├── fps.py             # счётчик FPS
│       └── logger.py          # логирование
│
├── tests/
│   ├── test_features.py
│   ├── test_smoother.py
│   └── test_jutsu_matcher.py
│
└── docs/
    ├── report.md              # отчёт для преподавателя
    └── demo.gif               # демонстрация работы