import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import storage

PNG_1X1 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "data" / "scans.sqlite3"
        storage.initialize(self.db_path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_draft_promote_and_persistence(self):
        counts = {"apple": 2, "banana": 1, "orange": 0, "pear": 0}
        detections = [
            {"class": "apple", "confidence": 0.91, "box": [10.0, 10.0, 50.0, 50.0]},
            {"class": "apple", "confidence": 0.85, "box": [60.0, 10.0, 100.0, 50.0]},
            {"class": "banana", "confidence": 0.77, "box": [10.0, 60.0, 80.0, 90.0]},
        ]
        storage.save_draft(
            self.db_path, "tok1", "basket.png", "fruit_state_roboflow.pt", 0.25,
            PNG_1X1, counts, detections, latency_ms=14.2, original=PNG_1X1, original_size=(100, 100),
        )
        draft = storage.load_draft(self.db_path, "tok1")
        self.assertIsNotNone(draft)
        self.assertEqual(draft["filename"], "basket.png")
        img_bytes, mime = storage.load_draft_image(self.db_path, "tok1")
        self.assertEqual(img_bytes, PNG_1X1)
        self.assertEqual(mime, "image/png")

        scan_id = storage.promote_draft_to_scan(self.db_path, "tok1", notes="test scene")
        self.assertIsNotNone(scan_id)
        self.assertEqual(storage.promote_draft_to_scan(self.db_path, "tok1"), scan_id)

        rows = storage.list_scans(self.db_path)
        self.assertEqual(len(rows), 1)
        saved = storage.load_scan(self.db_path, scan_id)
        self.assertEqual(saved["notes"], "test scene")
        self.assertEqual(json.loads(saved["counts"]), counts)
        saved_img, saved_mime = storage.load_scan_image(self.db_path, scan_id)
        self.assertEqual(saved_img, PNG_1X1)
        self.assertEqual(saved_mime, "image/png")
        self.assertEqual(storage.get_fruit_totals(self.db_path), counts)

    def test_export_csv_and_json(self):
        counts = {"apple": 1, "banana": 0, "orange": 0, "pear": 1}
        dets = [
            {"class": "apple", "confidence": 0.9, "box": [1.0, 2.0, 3.0, 4.0], "appearance_prediction": "no_visible_defects"},
            {"class": "pear", "confidence": 0.7, "box": [5.0, 6.0, 7.0, 8.0]},
        ]
        scan_id = storage.save_scan(
            self.db_path, "mix.jpg", "fruit_state_roboflow.pt", 0.25, PNG_1X1, counts, dets, notes="kitchen", latency_ms=12.5,
        )
        empty_id = storage.save_scan(
            self.db_path, "empty.jpg", "fruit_state_roboflow.pt", 0.25, PNG_1X1,
            {"apple": 0, "banana": 0, "orange": 0, "pear": 0}, [],
        )

        csv_single = storage.export_csv(self.db_path, scan_id).decode("utf-8-sig")
        rows_single = list(csv.DictReader(io.StringIO(csv_single)))
        self.assertEqual(len(rows_single), 2)
        self.assertEqual(rows_single[0]["class"], "apple")
        self.assertEqual(rows_single[1]["class"], "pear")

        csv_all = storage.export_csv(self.db_path).decode("utf-8-sig")
        rows_all = list(csv.DictReader(io.StringIO(csv_all)))
        self.assertEqual(len(rows_all), 3)
        self.assertEqual(rows_all[2]["filename"], "empty.jpg")
        self.assertEqual(rows_all[2]["class"], "")

        payload = json.loads(storage.export_json(self.db_path).decode("utf-8"))
        self.assertEqual(payload["scene_count"], 2)
        self.assertEqual(payload["classes"], list(storage.CLASSES))
        self.assertEqual(payload["scenes"][0]["total_count"], 2)
        self.assertEqual(payload["scenes"][1]["id"], empty_id)

    def test_delete_scan_removes_record_and_image(self):
        scan_id = storage.save_scan(
            self.db_path, "del.png", "fruit_state_roboflow.pt", 0.25, PNG_1X1,
            {"apple": 1, "banana": 0, "orange": 0, "pear": 0}, [],
        )
        row = storage.load_scan(self.db_path, scan_id)
        img_file = storage.resolve_image_path(self.db_path, row["image_path"])
        self.assertTrue(img_file.is_file())
        self.assertTrue(storage.delete_scan(self.db_path, scan_id))
        self.assertFalse(storage.delete_scan(self.db_path, scan_id))
        self.assertIsNone(storage.load_scan(self.db_path, scan_id))
        self.assertFalse(img_file.exists())


if __name__ == "__main__":
    unittest.main()
