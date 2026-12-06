# Фруктоскоп

Локальное веб-приложение на Flask для детекции и подсчёта фруктов на фотографиях (`apple`, `banana`, `orange`, `pear`), хранения истории проверок в SQLite и экспорта результатов в CSV и JSON.

- **Сдаваемая версия:** тег `v1.0.0`.
- **Рабочая точка модели:** `fruit-app/fruit_state_roboflow.pt`, `imgsz=640`, `conf=0.25`, `IoU=0.50`.

## Идея и пользователь

Приложение автоматизирует подсчёт целых фруктов на фотографиях и ведение журнала проверок на локальном компьютере без отправки изображений во внешние сервисы. Целевые сценарии — домашний учёт продуктов и оценка калорийности, а также быстрая визуальная проверка партий фруктов.

Реализованные функции:
- **Загрузка изображений:** поддержка `JPEG` и `PNG` (до 20 МБ) через веб-интерфейс и встроенное демонстрационное фото.
- **Детекция и подсчёт:** отображение пронумерованных рамок, названий классов, уверенности модели и итогового количества по каждому из четырёх классов (`apple`, `banana`, `orange`, `pear`).
- **Визуальное состояние и ручная коррекция:** экспериментальная отметка видимых повреждений плодов, интерактивная правка рамок (добавление, удаление, смена класса) и ручная правка количества до сохранения.
- **Сохранение и история:** запись выбранной сцены в локальную базу SQLite (`data/scans.sqlite3`) с датой, файлом изображения (`data/images/`), результатами детекции, временем инференса и заметкой; история и график последних 12 проверок сохраняются после перезапуска приложения.
- **Экспорт:** выгрузка отдельной записи или всей истории в `CSV` и `JSON`.
- **КБЖУ (дополнительно):** расчёт калорийности и БЖУ по данным [USDA FoodData Central (SR Legacy)](https://fdc.nal.usda.gov/) с базой расчёта на 100 г съедобной части и возможностью вручную задать массу порции в граммах.

## Установка и запуск

- **Поддерживаемое окружение:** Python 3.12 (Windows 10/11, Linux, macOS).
- **Зависимости (`fruit-app/requirements.txt`):**
  - `Flask==3.1.3`
  - `ultralytics==8.4.227`
  - `pillow==12.3.0`

Веса `fruit-app/fruit_state_roboflow.pt` уже включены в репозиторий; повторное обучение для запуска не требуется.

### Быстрый запуск (Windows)

```bat
fruit-app\start.bat
```

Скрипт создаёт виртуальное окружение `fruit-app\.venv`, устанавливает зависимости и запускает сервер на `http://127.0.0.1:8501/`.

### Ручная установка и запуск (Windows / Linux / macOS)

```bash
cd fruit-app
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate
pip install -r requirements.txt
python web.py
```

После запуска откройте `http://127.0.0.1:8501/`.

Дополнительные переменные окружения:
- `FRUIT_WEIGHTS` — путь к альтернативному файлу весов `.pt`.
- `FRUIT_DB` — путь к файлу базы данных SQLite (по умолчанию `fruit-app/data/scans.sqlite3`).
- `FRUIT_IMGSZ` — размер входного изображения (по умолчанию `640` для `fruit_state_roboflow.pt`).

## Структура проекта

```text
.
├── .gitignore
├── README.md
├── datasets/
│   └── rotten_set/                # Набор для локального дообучения (5 215 кадров, 8 классов, train/valid/test)
└── fruit-app/
    ├── web.py                     # Flask-приложение и маршруты (загрузка, превью, сохранение, история, экспорт)
    ├── detector.py                # Инференс YOLO, нормализация классов и отрисовка рамок
    ├── storage.py                 # Слой работы с SQLite (таблицы scans и drafts), хранение фото, экспорт CSV/JSON
    ├── region_edits.py            # Валидация и применение ручных правок рамок
    ├── nutrition.py               # Расчёт КБЖУ на 100 г (USDA FoodData Central)
    ├── appearance_model.py        # Поддержка опциональной TorchScript-модели оценки внешнего вида
    ├── ui.py                      # Справочник целевых классов и цветовой палитры
    ├── evaluate.py                # Скрипт расчёта метрик (mAP50, mAP50:95, P/R/F1, Macro F1, MAE) и пакетного инференса
    ├── fruit_state_roboflow.pt    # Итоговые веса модели YOLO11m (8 подклассов -> 4 целевых класса)
    ├── requirements.txt           # Зафиксированные версии зависимостей
    ├── start.bat                  # Скрипт запуска под Windows
    ├── templates/                 # HTML-шаблоны Jinja2 (base, index, result, history)
    ├── assets/                    # Стили, JS-модули (upload, region-editor, history-chart, kbzhu), шрифты и vendor-библиотеки
    ├── tests/                     # Автоматические модульные и интеграционные тесты (unittest)
    └── docs/
        ├── metrics.md             # Сводка метрик и сравнение экспериментов
        ├── data-sources/          # Манифесты и лицензии обучающих источников
        ├── local-finetune/        # Журнал и отчёты локального дообучения (5 эпох на rotten_set)
        ├── test-real/             # Контрольный набор реальных фото (33 кадра, YOLO-разметка, отчёты)
        └── test-synthetic/        # Синтетический стресс-тест подсчёта (12 сцен, expected_counts.csv, compare.py)
```

База данных `fruit-app/data/scans.sqlite3` создаётся автоматически при первом запуске и содержит две таблицы:
- `drafts` — временные черновики результатов до подтверждения сохранения (очищаются старше 24 часов).
- `scans` — сохранённые проверки (дата, имя файла, модель, порог, относительный путь к изображению в `data/images/`, JSON подсчётов и рамок, заметка, время инференса и денормализованные счётчики по четырём классам).

## Данные

Целевые классы приложения: `apple`, `banana`, `orange`, `pear`. Итоговая модель обучена на 8 подклассах (`*_normal` и `*_damaged` для каждого вида), которые на этапе инференса и оценки сводятся к четырём основным классам.

Использованные наборы и манифесты (см. [fruit-app/docs/data-sources/](fruit-app/docs/data-sources/)):
- **Разметка вида и состояния:** [hbt123-123/fruit](https://github.com/hbt123-123/fruit/tree/e138a54a294359eecee3b4261b56dce6b76d9e2f/dataset) (CC BY 4.0), [Freshness Fruits and Vegetables v7 (Roboflow)](https://universe.roboflow.com/college-74jj5/freshness-fruits-and-vegetables/dataset/7), [Fruit-freshness-detection-dataset](https://github.com/zijianchen98/Fruit-freshness-detection-dataset) (Apache 2.0) — 1 236 записей в [fruit-damage/manifest.csv](fruit-app/docs/data-sources/fruit-damage/manifest.csv).
- **Дополнительные бытовые и контрольные фото:** [Open Images V5/V7](https://storage.googleapis.com/openimages/web/download_v7.html) и [Fruit Images for Object Detection (Kaggle)](https://www.kaggle.com/datasets/mbkinaci/fruit-images-for-object-detection) (CC0) — 356 записей в [ordinary-photos/ordinary_manifest.csv](fruit-app/docs/data-sources/ordinary-photos/ordinary_manifest.csv) и 39 зелёных яблок в [green-apple/open_images_manifest.csv](fruit-app/docs/data-sources/green-apple/open_images_manifest.csv).
- **Контрольный набор реальных фото ([fruit-app/docs/test-real/](fruit-app/docs/test-real/)):** 33 изображения, 88 размеченных объектов (28 яблок, 24 банана, 25 апельсинов, 11 груш), разметка в формате YOLO и манифест лицензий [test_manifest.csv](fruit-app/docs/test-real/test_manifest.csv).
- **Синтетический стресс-тест ([fruit-app/docs/test-synthetic/](fruit-app/docs/test-synthetic/)):** 12 сложных сцен с плотной выкладкой и перекрытиями и таблицей эталонных количеств [expected_counts.csv](fruit-app/docs/test-synthetic/expected_counts.csv).

### Набор для локального дообучения (`rotten_set` → 8 классов)

Для локального дообучения и дополнительной проверки использован внешний открытый архив [datasets/rotten_set/](datasets/rotten_set/) (конфигурация [data.yaml](datasets/rotten_set/data.yaml)) — это сторонний публичный датасет (не собственная фотосъёмка команды), приведённый нами к 8-классовой схеме `fruit_state_roboflow.pt`, при этом сами прогоны дообучения и все приведённые ниже метрики получены и рассчитаны нами самостоятельно локально через `fruit-app/evaluate.py`. Исходная 28-классовая разметка отображена следующим образом: `Fresh` и `Semifresh` сведены в `*_normal`, `Rotten` и `Semirotten` — в `*_damaged` для `apple`, `banana`, `orange`, `pear`; кадры с нецелевыми фруктами (`Mango`, `Melon`, `Peach`) сохранены как негативные примеры без целевых рамок.

| Раздел | Кадры (с объектами / без объектов) | `apple` (`normal` / `damaged`) | `banana` (`normal` / `damaged`) | `orange` (`normal` / `damaged`) | `pear` (`normal` / `damaged`) | Всего объектов |
|---|---:|---:|---:|---:|---:|---:|
| `train` | 4 332 (3 080 / 1 252) | 1 081 (536 / 545) | 1 622 (1 176 / 446) | 478 (235 / 243) | 321 (149 / 172) | 3 502 |
| `valid` | 589 (403 / 186) | 125 (59 / 66) | 198 (140 / 58) | 71 (35 / 36) | 53 (18 / 35) | 447 |
| `test` | 294 (215 / 79) | 63 (29 / 34) | 110 (76 / 34) | 45 (21 / 24) | 30 (11 / 19) | 248 |
| **Всего** | **5 215 (3 698 / 1 517)** | **1 269** | **1 930** | **594** | **404** | **4 197** |

При формировании разбиений выполнена дедупликация по SHA-256 и перцептивному хэшу (dHash), а кадры одного автора/серии сгруппированы в одном разделе без пересечения с тестовой выборкой.

## Модель и обучение

- **Архитектура:** YOLO11m (детекция объектов, Ultralytics `8.4.227`).
- **Исходные веса:** [Piyu12/fruit-veg-yolo11m-detector](https://huggingface.co/Piyu12/fruit-veg-yolo11m-detector).
- **Итоговые веса:** [fruit-app/fruit_state_roboflow.pt](fruit-app/fruit_state_roboflow.pt) (SHA-256: `0c98a9945f53096e1c736ec4f9701bb92f8efd3443d833c47cca69951d1830f9`).
- **Журнал и артефакты запуска в Kaggle:** [лог исходного запуска](https://www.kaggle.com/code/rustemgaleev/notebooka0ad3e30df/log?scriptVersionId=378457158) · [файлы исходного запуска](https://www.kaggle.com/code/rustemgaleev/notebooka0ad3e30df/output?scriptVersionId=378457158).
- **Параметры обучения и инференса:** 15 эпох в Kaggle (GPU), вход `imgsz=640`, рабочий порог уверенности `conf=0.25`, порог сопоставления `IoU=0.50`.
- **Валидация обучения (15-я эпоха, 8 классов состояния):** Precision `0.8884`, Recall `0.7487`, mAP50 `0.8487`, mAP50:95 `0.6316`.
- **Выбор итоговых весов:** на дополнительном прогоне с акцентом на груши число верно найденных груш на контрольных реальных фото выросло с 5 до 7 из 11, но суммарная абсолютная ошибка подсчёта по всем видам увеличилась с 40 до 46, поэтому в итоговую сборку выбраны веса исходного запуска `fruit_state_roboflow.pt`.

Команда воспроизведения обучения (YOLO Detect):

```bash
yolo detect train model=fruit_veg_yolo11m.pt data=data.yaml epochs=15 imgsz=640 batch=8 seed=42
```

### Локальное дообучение на наборе `rotten_set` (5 эпох)

- **Базовые веса:** `fruit_state_roboflow.pt` (YOLO11m, перенесено 649/649 слоёв без сброса головы детекции).
- **Окружение:** Windows 11, NVIDIA GeForce RTX 3080 (`cuda:0`), Ultralytics `8.4.227`.
- **Параметры:** `epochs=5`, `imgsz=640`, `batch=16`, `optimizer=AdamW`, `lr0=0.0005`, `seed=42`, `workers=4`.
- **Журнал и отчёты локального запуска:** [results.csv](fruit-app/docs/local-finetune/results.csv) · [args.yaml](fruit-app/docs/local-finetune/args.yaml) · [eval_rotten_test.json](fruit-app/docs/local-finetune/eval_rotten_test.json) · [eval_real_test.json](fruit-app/docs/local-finetune/eval_real_test.json).

```bash
yolo detect train model=fruit_state_roboflow.pt data=datasets/rotten_set/data.yaml epochs=5 imgsz=640 batch=16 device=0 optimizer=AdamW lr0=0.0005 seed=42
```

**Результаты эксперимента (собственные локальные замеры для весов после 5 эпох):**
- `rotten_set/valid` (589 кадров, 8 классов состояния): Precision `0.820`, Recall `0.818`, mAP50 `0.865`, mAP50:95 `0.655`.
- `rotten_set/test` (294 кадра, в т.ч. 79 без целевых объектов; 4 целевых класса, `conf=0.25`, `IoU=0.50`, RTX 3080, среднее `15.10 мс/кадр`): mAP50 `0.8851`, mAP50:95 `0.6592`, Macro F1 `0.8408`, Count MAE `0.2891`, Total MAE `0.2619`, точный подсчёт `249 / 294`.
- `docs/test-real` (33 реальных кадра, среднее `13.87 мс/кадр`): mAP50 `0.5131`, mAP50:95 `0.3149`, Macro F1 `0.4633`, Count MAE `1.9697`, точный подсчёт `5 / 33` (против `mAP50=0.6962`, `Macro F1=0.6510`, `Count MAE=1.2121`, `12 / 33` у исходной модели `fruit_state_roboflow.pt`).

Из-за смещения домена (в `rotten_set` преобладают одиночные крупные планы) дообученная версия хуже обобщается на сложные реальные сцены, поэтому для итогового веб-приложения и прогона набора организаторов оставлены веса `fruit_state_roboflow.pt`.

## Проверка качества

### Команды прогона

Оценка на размеченном наборе в формате YOLO:

```bash
python fruit-app/evaluate.py --data fruit-app/docs/test-real/data.yaml --split test --imgsz 640 --conf 0.25 --iou 0.50 --out-json fruit-app/docs/test-real/eval_summary.json
```

Пакетный прогон на папке с фотографиями (без разметки):

```bash
python fruit-app/evaluate.py --predict-dir path/to/images --imgsz 640 --conf 0.25 --out-json predictions.json --out-csv predictions.csv
```

### Результаты на контрольном наборе реальных фото (`docs/test-real`)

- **Выборка:** 33 изображения (88 размеченных объектов), до ручных правок.
- **Настройки:** `fruit_state_roboflow.pt`, `imgsz=640`, `conf=0.25`, `IoU=0.50`.
- **Оборудование и скорость:** Windows 11, Intel64 CPU + NVIDIA GeForce RTX 3080 (`cuda:0`), среднее время инференса **13.62 мс/кадр** (медиана **13.66 мс/кадр**).

| Метрика | Значение |
|---|---:|
| mAP50 | **0.6962** |
| mAP50:95 | **0.4889** |
| Macro F1 (4 класса) | **0.6510** |
| Средняя абсолютная ошибка подсчёта (MAE по видам на кадр) | **1.2121** |
| Средняя абсолютная ошибка общего числа объектов (Total MAE) | **0.8485** |
| Точное совпадение подсчёта по всем 4 классам | **12 / 33** |

Поклассовые метрики (`conf=0.25`, `IoU=0.50`):

| Класс | Размечено (GT) | Предсказано | TP | Precision | Recall | F1 | AP50 | AP50:95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `apple` | 28 | 29 | 23 | 0.7931 | 0.8214 | 0.8070 | 0.8468 | 0.6532 |
| `banana` | 24 | 13 | 12 | 0.9231 | 0.5000 | 0.6486 | 0.7801 | 0.4295 |
| `orange` | 25 | 20 | 14 | 0.7000 | 0.5600 | 0.6222 | 0.6359 | 0.4819 |
| `pear` | 11 | 8 | 5 | 0.6250 | 0.4545 | 0.5263 | 0.5220 | 0.3909 |

Подробное сравнение с экспериментальными весами и синтетическим набором приведено в [fruit-app/docs/metrics.md](fruit-app/docs/metrics.md), полный JSON-отчёт — в [fruit-app/docs/test-real/eval_summary.json](fruit-app/docs/test-real/eval_summary.json).

### Результаты на наборе данных организаторов

Прогон выполнен на зафиксированных весах `fruit_state_roboflow.pt` (`imgsz=640`, `conf=0.25`, `IoU=0.50`) без дообучения, подбора порога и ручных правок.

- **Выборка:** 367 изображений, 626 размеченных объектов (`to_test/annotations.json`).
- **Оборудование и скорость:** Windows 11, Intel64 CPU + NVIDIA GeForce RTX 3080 (`cuda:0`), среднее время инференса **24.54 мс/кадр** (медиана **14.95 мс/кадр**).
- **Отчёты прогона:** [org_eval.json](fruit-app/docs/organizer-test/org_eval.json) · [org_predictions.json](fruit-app/docs/organizer-test/org_predictions.json).

| Метрика | Значение |
|---|---:|
| mAP50 | **0.6455** |
| mAP50:95 | **0.4876** |
| Macro F1 (4 класса) | **0.6113** |
| Средняя абсолютная ошибка подсчёта (MAE по видам на кадр) | **1.2916** |
| Средняя абсолютная ошибка общего числа объектов (Total MAE) | **0.7956** |
| Точное совпадение подсчёта по всем 4 классам | **198 / 367** |

Поклассовые метрики на наборе организаторов (`conf=0.25`, `IoU=0.50`):

| Класс | Размечено (GT) | Предсказано | TP | Precision | Recall | F1 | AP50 | AP50:95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `apple` | 159 | 150 | 103 | 0.6867 | 0.6478 | 0.6667 | 0.6398 | 0.4912 |
| `banana` | 171 | 146 | 127 | 0.8699 | 0.7427 | 0.8013 | 0.9035 | 0.6949 |
| `orange` | 128 | 272 | 97 | 0.3566 | 0.7578 | 0.4850 | 0.5835 | 0.4493 |
| `pear` | 168 | 92 | 64 | 0.6957 | 0.3810 | 0.4923 | 0.4554 | 0.3149 |

## Тесты и проверки

Реализованы автоматические тесты на базе стандартного модуля `unittest` в каталоге `fruit-app/tests/`:
- `test_storage.py` — инициализация SQLite, черновики, перенос в `scans`, сохранение после переподключения, удаление, экспорт в CSV и JSON.
- `test_region_edits.py` — ручное добавление, удаление, переклассификация рамок и отклонение некорректных данных.
- `test_nutrition.py` — расчёт КБЖУ по умолчанию, с пользовательской массой и при пустом наборе.
- `test_detector.py` — выбор устройства, маппинг подклассов (`*_normal`, `*_damaged`, `green_orange`), обработка ошибок классов и повреждённых изображений.
- `test_evaluate.py` — нормализация классов, матрица IoU, сопоставление предсказаний, разбор `data.yaml` и YOLO-разметки.
- `test_web.py` — интеграционные тесты маршрутов Flask (`/`, `/analyze`, `/preview/<token>`, `/preview/<token>/save`, `/history`, экспорт CSV/JSON, удаление).

Команда запуска:

```bash
python -m unittest discover -s fruit-app/tests -v
```

В окружении с установленным `Flask` выполняются все 20 тестов (без `Flask` — 17 модульных тестов проходят, 3 маршрутных теста пропускаются с уведомлением).

## Демонстрация и ограничения

Сценарий работы:
1. Откройте `http://127.0.0.1:8501/`, загрузите фотографию JPEG/PNG или нажмите «Попробовать на примере».
2. На странице результата отображаются пронумерованные рамки, список плодов с уверенностью, суммарный подсчёт по видам и расчёт КБЖУ.
3. При необходимости откройте «Исправить рамки» или «Исправить количество», добавьте заметку и нажмите «Сохранить в историю».
4. В разделе «История» доступны все сохранённые проверки после перезапуска приложения, сводный график и выгрузка в CSV или JSON.

Известные ограничения и типовые ошибки:
- **Цитрусовые вне целевых классов:** лимоны и мандарины не входят в 4 целевых класса и могут ошибочно классифицироваться как `orange`.
- **Плотные связки и перекрытия:** при сильном перекрытии в связках бананов или в плотных группах груш и яблок часть экземпляров может пропускаться (снижение Recall по `banana` и `pear`).
- **Оценка внешнего вида:** отметка видимых повреждений носит экспериментальный характер и опирается только на видимые признаки поверхности на фото.

## Источники и компоненты

- **Модель и фреймворк:** Ultralytics YOLO11m (`8.4.227`), стартовые веса [Piyu12/fruit-veg-yolo11m-detector](https://huggingface.co/Piyu12/fruit-veg-yolo11m-detector).
- **Данные:** [Fruit Images for Object Detection](https://www.kaggle.com/datasets/mbkinaci/fruit-images-for-object-detection) (CC0), [Open Images V7](https://storage.googleapis.com/openimages/web/download_v7.html), [hbt123-123/fruit](https://github.com/hbt123-123/fruit/tree/e138a54a294359eecee3b4261b56dce6b76d9e2f/dataset) (CC BY 4.0), [Freshness Fruits and Vegetables v7](https://universe.roboflow.com/college-74jj5/freshness-fruits-and-vegetables/dataset/7), [Fruit-freshness-detection-dataset](https://github.com/zijianchen98/Fruit-freshness-detection-dataset) (Apache 2.0).
- **КБЖУ:** [USDA FoodData Central (SR Legacy)](https://fdc.nal.usda.gov/).
- **Оценка качества:** методика [COCO Detection Evaluation](https://cocodataset.org/dataset/detection-eval.htm).
- **Интерфейс и ресурсы:** Flask (`3.1.3`), Pillow (`12.3.0`), локальные иконки Lucide (`0.468.0`, ISC/MIT), графики Chart.js (`4.4.9`, MIT), шрифты Manrope и PT Serif (OFL) — лицензии в [fruit-app/assets/vendor/](fruit-app/assets/vendor/); источник демонстрационного фото указан в [fruit-app/assets/demo-source.txt](fruit-app/assets/demo-source.txt).
