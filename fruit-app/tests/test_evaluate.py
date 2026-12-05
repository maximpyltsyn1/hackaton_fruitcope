import sys
import tempfile
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import evaluate


class EvaluateTests(unittest.TestCase):
    def test_normalize_class_name(self):
        self.assertEqual(evaluate.normalize_class_name("apple_normal"), "apple")
        self.assertEqual(evaluate.normalize_class_name("pear_damaged"), "pear")
        self.assertEqual(evaluate.normalize_class_name("green_orange"), "orange")
        self.assertIsNone(evaluate.normalize_class_name("lemon"))

    def test_box_iou_and_matching(self):
        iou = evaluate.box_iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [20, 20, 30, 30]])
        self.assertAlmostEqual(iou[0, 0], 1.0)
        self.assertAlmostEqual(iou[0, 1], 0.0)

        gts = {"img1.jpg": [[0, 0, 10, 10]]}
        preds = [
            {"image": "img1.jpg", "box": [0, 0, 10, 10], "confidence": 0.9},
            {"image": "img1.jpg", "box": [0, 0, 10, 10], "confidence": 0.8},
        ]
        stats = evaluate.match_at_threshold(preds, gts, iou_thr=0.5)
        self.assertEqual(stats["tp"], 1)
        self.assertEqual(stats["fp"], 1)
        self.assertEqual(stats["fn"], 0)
        self.assertAlmostEqual(stats["precision"], 0.5)
        self.assertAlmostEqual(stats["recall"], 1.0)

    def test_load_data_yaml_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            yaml_path = root / "data.yaml"
            yaml_path.write_text("test: test/images\nnames:\n- apple_normal\n- pear_damaged\n", encoding="utf-8")
            cfg = evaluate.load_data_yaml(yaml_path)
            self.assertEqual(cfg["test"], "test/images")
            self.assertEqual(cfg["names"], ["apple_normal", "pear_damaged"])

            lbl = root / "sample.txt"
            lbl.write_text("0 0.5 0.5 0.2 0.4\n1 0.25 0.25 0.1 0.1\n", encoding="utf-8")
            boxes = evaluate.load_yolo_labels(lbl, 100, 100, cfg["names"])
            self.assertEqual(len(boxes), 2)
            self.assertEqual(boxes[0]["class"], "apple")
            self.assertEqual(boxes[1]["class"], "pear")

    def test_negative_frame_counts_false_positive(self):
        gts = {"empty.jpg": []}
        preds = [{"image": "empty.jpg", "box": [10, 10, 50, 50], "confidence": 0.7}]
        stats = evaluate.match_at_threshold(preds, gts, iou_thr=0.5)
        self.assertEqual(stats["gt"], 0)
        self.assertEqual(stats["tp"], 0)
        self.assertEqual(stats["fp"], 1)
        self.assertEqual(stats["precision"], 0.0)

    def test_class_ids_mapping(self):
        self.assertEqual(evaluate.CLASS_IDS, {"apple": 1, "banana": 2, "pear": 3, "orange": 4})


if __name__ == "__main__":
    unittest.main()
