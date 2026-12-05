from io import BytesIO
import sys
import unittest
from pathlib import Path

from PIL import Image, UnidentifiedImageError

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import detector


class FakeTensor:
    def __init__(self, values):
        self._values = values

    def tolist(self):
        return self._values


class FakeBoxes:
    def __init__(self, cls_ids, confs, boxes):
        self.cls = FakeTensor(cls_ids)
        self.conf = FakeTensor(confs)
        self.xyxy = FakeTensor(boxes)


class FakeResult:
    def __init__(self, cls_ids, confs, boxes):
        self.boxes = FakeBoxes(cls_ids, confs, boxes)


class FakeModel:
    def __init__(self, names, preds):
        self.names = names
        self._preds = preds

    def predict(self, image, **kwargs):
        return [FakeResult(*self._preds)]


def make_jpeg_bytes(size=(200, 150)):
    buf = BytesIO()
    Image.new("RGB", size, (120, 180, 90)).save(buf, format="JPEG")
    return buf.getvalue()


class DetectorTests(unittest.TestCase):
    def test_select_device_explicit(self):
        self.assertEqual(detector.select_device("cpu"), "cpu")

    def test_analyze_maps_states_and_sorts(self):
        names = {
            0: "apple_normal",
            1: "apple_damaged",
            2: "banana_normal",
            3: "orange_normal",
            4: "pear_normal",
        }
        model = FakeModel(
            names,
            (
                [1, 0, 2],
                [0.62, 0.91, 0.78],
                [[5, 5, 45, 45], [50, 50, 120, 120], [130, 10, 190, 90]],
            ),
        )
        preview, counts, detections, latency_ms, size = detector.analyze(
            model, make_jpeg_bytes(), threshold=0.25, imgsz=640, device="cpu", include_source_size=True,
        )
        self.assertEqual(size, (200, 150))
        self.assertEqual(counts, {"apple": 2, "banana": 1, "orange": 0, "pear": 0})
        self.assertEqual(detections[0]["class"], "apple")
        self.assertEqual(detections[0]["appearance_prediction"], "no_visible_defects")
        self.assertEqual(detections[2]["appearance_prediction"], "visible_damage")
        self.assertGreaterEqual(latency_ms, 0.0)
        with Image.open(BytesIO(preview)) as out_img:
            self.assertEqual(out_img.format, "JPEG")

    def test_missing_class_raises(self):
        model = FakeModel({0: "apple_normal"}, ([], [], []))
        with self.assertRaises(detector.ModelClassError):
            detector.analyze(model, make_jpeg_bytes(), threshold=0.25, device="cpu")

    def test_invalid_image_raises(self):
        names = {0: "apple", 1: "banana", 2: "orange", 3: "pear"}
        model = FakeModel(names, ([], [], []))
        with self.assertRaises(UnidentifiedImageError):
            detector.analyze(model, b"not-an-image", threshold=0.25, device="cpu")


if __name__ == "__main__":
    unittest.main()
