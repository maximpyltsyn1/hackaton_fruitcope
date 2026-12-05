# Подборка для дообучения на зелёные яблоки

Дополнительный экспериментальный набор, использованный в эксперименте `joint` для улучшения распознавания зелёных яблок (`apple_normal`, класс 0) при сохранении качества по остальным классам.

- `open_images_manifest.csv` — 39 отобранных изображений зелёных яблок из Open Images V5 (`validation` и `test`) с указанием авторства и лицензий.
- `replay_manifest.csv` — 450 размеченных кадров всех восьми классов из `hbt123-123/fruit` и `Fruit-freshness-detection-dataset` для предотвращения деградации исходных классов.

## Источники и лицензии

- [Open Images V7 / V5](https://storage.googleapis.com/openimages/web/download_v7.html) — авторство и лицензия каждого кадра указаны в `open_images_manifest.csv`.
- [zyhwp / hbt123-123 fruit](https://universe.roboflow.com/zyhwp/fruit-c4mlc) (CC BY 4.0) и [Fruit-freshness-detection-dataset](https://github.com/zijianchen98/Fruit-freshness-detection-dataset) (Apache 2.0, см. `LICENSE-freshness.txt`).
