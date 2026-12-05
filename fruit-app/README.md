# Фруктоскоп

Локальное веб-приложение для распознавания яблок, бананов, апельсинов и груш, ведения истории проверок и экспорта результатов в CSV и JSON.

Полная документация проекта, описание данных, метрик, тестов и архитектуры находится в корневом [README.md](../README.md).

## Быстрый запуск

- **Windows:** запустите `start.bat` и откройте `http://127.0.0.1:8501/`.
- **Вручную:**

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python web.py
```

Для проверки без загрузки собственного фото на главной странице доступна кнопка «Попробовать на примере» (источник фото: [assets/demo-source.txt](assets/demo-source.txt)). База данных истории создаётся автоматически в `data/scans.sqlite3`.

## Материалы и ссылки

- [Лог обучения в Kaggle](https://www.kaggle.com/code/rustemgaleev/notebooka0ad3e30df/log?scriptVersionId=378457158) · [Файлы запуска в Kaggle](https://www.kaggle.com/code/rustemgaleev/notebooka0ad3e30df/output?scriptVersionId=378457158)
- [Стартовые веса Piyu12 YOLO11m](https://huggingface.co/Piyu12/fruit-veg-yolo11m-detector) · [hbt123-123/fruit](https://github.com/hbt123-123/fruit/tree/e138a54a294359eecee3b4261b56dce6b76d9e2f/dataset) · [Freshness Fruits and Vegetables v7](https://universe.roboflow.com/college-74jj5/freshness-fruits-and-vegetables/dataset/7)
- [Описания и манифесты источников](docs/data-sources/) · [Метрики и методика](docs/metrics.md) · [Тестовые реальные фото](docs/test-real/) · [Синтетический тест](docs/test-synthetic/) · [Лицензии интерфейса](assets/vendor/)
