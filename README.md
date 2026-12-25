# Generation Fashion-MNIST: Conditional Flow Matching vs DDPM

Условная генерация изображений Fashion-MNIST по 10 классам: сравнение Flow Matching и DDPM. Вся логика обучения и проверки находится в двух ноутбуках:

- `train.ipynb` — обучение замороженного классификатора и генераторов (Flow Matching и DDPM);
- `test.ipynb` — загрузка обученных моделей, генерация на фиксированных шумах, расчёт метрик и анализ результатов.

Ноутбук `test.ipynb` не обучает модели и не содержит определений архитектур: `train.ipynb` экспортирует модели в TorchScript, а `test.ipynb` загружает их через `torch.jit.load`.

## Состав репозитория

- `train.ipynb` — обучение моделей;
- `test.ipynb` — проверка и оценка качества;
- `pyproject.toml`, `uv.lock` — зависимости проекта;
- `README.md` — описание проекта.

Папки `data/` и `docs/` в репозиторий не включаются и создаются локально при работе. Обученные модели (`models/`) и результаты проверки (`results/`) добавлены в репозиторий.

## Установка и запуск

Требуется Python 3.14 (см. `pyproject.toml`). Рекомендуется использовать `uv`:

```bash
uv sync
uv run jupyter lab
```

Либо установить зависимости из `pyproject.toml` вручную и запустить JupyterLab из корня проекта. Запускать ноутбуки нужно из корневой папки проекта, чтобы пути `./data`, `models/` и `results/` разрешались корректно.

## `train.ipynb` — обучение без теста

Ноутбук работает только с обучающей и валидационной частями Fashion-MNIST: из 60 000 обучающих изображений 5 000 выделяются в валидацию. Официальный тестовый набор здесь не загружается.

Что реализовано:

- условная U-Net: каналы 16/32/64, time-embedding 64, class-embedding 32, cond-вектор 64;
- Flow Matching: линейный путь `x_t = (1 - t) x_0 + t x_1`, цель — скорость `x_1 - x_0`, loss — MSE;
- DDPM: расписание `beta` от `1e-4` до `2e-2`, 1000 шагов, предсказание шума, loss — MSE к добавленному шуму;
- замороженный классификатор `FashionClassifier`, обучаемый только на train/val; он используется в `test.ipynb` для оценки соответствия генераций заданному классу;
- экспорт архитектуры и весов в TorchScript для `test.ipynb`.

Основные настройки находятся в первой ячейке кода:

- `TRAIN_METHODS = ("fm", "ddpm")` — какие генераторы обучать; можно оставить только один метод;
- `TRAIN_CLASSIFIER = True` — обучать ли классификатор;
- быстрый режим по умолчанию: `TRAIN_STEPS = 5000`, `CLASSIFIER_EPOCHS = 3`;
- полный бюджет: `TRAIN_STEPS = 30000`, `CLASSIFIER_EPOCHS = 10`;
- `BATCH_SIZE = 128`, `LEARNING_RATE = 2e-4`, `WEIGHT_DECAY = 1e-4`, `GRAD_CLIP = 1.0`;
- `DEVICE_NAME = "auto"` — автоматический выбор CPU/GPU;
- `VAL_INTERVAL = 500`, `VAL_BATCHES = 20`, `SAVE_EVERY = 2500`, `LOG_INTERVAL = 100`.

После выполнения `train.ipynb` сохраняются:

- `models/classifier.pt` — state-dict замороженного классификатора;
- `models/fm_unet.pt`, `models/fm_unet_best.pt` — финальный и лучший по validation чекпоинты Flow Matching;
- `models/ddpm_unet.pt`, `models/ddpm_unet_best.pt` — финальный и лучший по validation чекпоинты DDPM;
- `models/classifier_ts.pt`, `models/fm_unet_ts.pt`, `models/ddpm_unet_ts.pt` — TorchScript-модели (архитектура + веса) для `test.ipynb`;
- `results/train_fm_history.csv`, `results/train_ddpm_history.csv` — история обучения генераторов;
- `results/classifier_val_metrics.json` — accuracy классификатора на валидации.

## `test.ipynb` — проверка и оценка

Ноутбук загружает TorchScript-модели из `models/` и метаданные из state-dict чекпоинтов (`method`, `val_acc`, `diffusion_config`, `step`, `val_loss`). Архитектуры моделей в нём не дублируются.

Что выполняется:

1. Отдельная проверка accuracy классификатора на официальном тесте Fashion-MNIST (`results/classifier_test_metrics.json`).
2. Генерация на фиксированных исходных шумах и метках для всех найденных генераторов:
   - Flow Matching: Euler и Heun, NFE 10 / 20 / 50;
   - DDPM: DDIM, NFE 10 / 20 / 50.
3. Замер времени генерации и метрик: classifier accuracy/confidence, разнообразие, доля близких дубликатов, расстояния до ближайших train-изображений.
4. Сохранение визуализаций: сетки генераций по классам, траектории «шум — изображение», пары «генерация — ближайшее train».
5. Сводная таблица и графики качество/стоимость.

Результаты проверки сохраняются в `results/`:

- `results/classifier_test_metrics.json` — accuracy классификатора на официальном тесте;
- `results/eval_noise_*.pt` — фиксированные шумы и метки;
- `results/metrics.csv`, `results/metrics.json` — метрики всех конфигураций;
- `results/grids/`, `results/trajectories/`, `results/nearest_neighbors/` — визуализации;
- `results/analysis.md`, `results/*.png` — сводный анализ и графики.

## Порядок работы

1. Открыть `train.ipynb`, при необходимости изменить переменные в ячейке настроек и выполнить ячейки по порядку. Дождаться сохранения файлов в `models/` и `results/`.
2. Открыть `test.ipynb` и выполнить ячейки по порядку. Ноутбук загрузит сохранённые TorchScript-модели и проведёт оценку.

.
