# Датасет состояния и видимых повреждений фруктов

Разметка YOLO Detect для четырёх видов фруктов (яблоки, бананы, апельсины, груши), разделённых на два визуальных состояния (8 классов в порядке, соответствующем `fruit_state_roboflow.pt`):

- `*_normal` — `Fresh` / `Semifresh` в `hbt123-123/fruit`, `fresh` / `normal` в `Fruit-freshness-detection-dataset`.
- `*_damaged` — `Rotten` / `Semirotten` в `hbt123-123/fruit`, `rotten` в `Fruit-freshness-detection-dataset`.
- `manifest.csv` — исходный файл, раздел и SHA-256 изображения (1 236 записей).

## Разделение и очистка

Исходные разделы `hbt123-123/fruit` сохранены; изображения второго источника сгруппированы по блокам соседних номеров для предотвращения утечки между `train`, `val` и `test`. Удалены точные дубликаты по имени и SHA-256, близкие по dHash кадры (включая зеркальные отражения), производные файлы с признаками поворота/отражения и изображения с артефактами поворота. Часть JPEG из `train` и `val` уменьшена до 640 px по длинной стороне с сохранением относительных координат рамок.

## Источники и лицензии

- zyhwp, hbt123-123 — [fruit (Roboflow)](https://universe.roboflow.com/zyhwp/fruit-c4mlc), CC BY 4.0, [разметка на GitHub](https://github.com/hbt123-123/fruit/tree/e138a54a294359eecee3b4261b56dce6b76d9e2f/dataset). Полигоны сведены к ограничивающим рамкам.
- zijianchen98 — [Fruit-freshness-detection-dataset](https://github.com/zijianchen98/Fruit-freshness-detection-dataset), Apache 2.0 (см. `LICENSE-freshness.txt`). Аннотации переведены из Pascal VOC в YOLO Detect.
