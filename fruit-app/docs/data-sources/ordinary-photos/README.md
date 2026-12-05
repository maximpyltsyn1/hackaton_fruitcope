# Подборка обычных бытовых фотографий

Набор реальных фотографий яблок, бананов, апельсинов и груш в бытовых условиях (по одному и группами, в мисках, на столе, в руках). При визуальном отборе исключены иллюстрации, неразмеченные обрезанные плоды и общие рамки на группу объектов. Поскольку исходные наборы размечают только вид фрукта, рамки записаны как `*_normal`.

- `ordinary_manifest.csv` — 356 записей с указанием источника, автора и лицензии.
- Дедупликация выполнена по SHA-256 и перцептивному хэшу с исключением пересечений с тестовой выборкой. Снимки одного автора из Open Images распределены в один раздел.

## Источники и лицензии

- [Open Images V7 / V5](https://storage.googleapis.com/openimages/web/download_v7.html) — авторство и лицензии указаны в `ordinary_manifest.csv`.
- [Fruit Images for Object Detection (Muhammed Büyükkinacı)](https://www.kaggle.com/datasets/mbkinaci/fruit-images-for-object-detection) — CC0; аннотации переведены из Pascal VOC в YOLO Detect.
- [zyhwp / hbt123-123 fruit](https://universe.roboflow.com/zyhwp/fruit-c4mlc) (CC BY 4.0) и [Fruit-freshness-detection-dataset](https://github.com/zijianchen98/Fruit-freshness-detection-dataset) (Apache 2.0, см. `LICENSE-freshness.txt`).
