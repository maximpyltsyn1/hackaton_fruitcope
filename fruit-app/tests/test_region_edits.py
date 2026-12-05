import json
import sys
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from region_edits import apply_regions


class RegionEditsTests(unittest.TestCase):
    def setUp(self):
        self.originals = [
            {"class": "apple", "confidence": 0.9, "box": [10.0, 20.0, 110.0, 120.0], "appearance_prediction": "no_visible_defects"},
            {"class": "orange", "confidence": 0.6, "box": [150.0, 20.0, 250.0, 120.0]},
        ]

    def test_reclassify_keep_and_add_manual(self):
        payload = json.dumps([
            {"index": 0, "fruit": "apple"},
            {"index": 1, "fruit": "pear"},
            {"index": None, "fruit": "banana", "box": [0.1, 0.2, 0.5, 0.6]},
        ])
        dets, counts = apply_regions(payload, self.originals, 200, 100)
        self.assertEqual(counts, {"apple": 1, "banana": 1, "orange": 0, "pear": 1})
        self.assertEqual(dets[0]["confidence"], 0.9)
        self.assertTrue(dets[1]["manual"])
        self.assertIsNone(dets[1]["confidence"])
        self.assertEqual(dets[2]["box"], [20.0, 20.0, 100.0, 60.0])
        self.assertTrue(dets[2]["manual"])

    def test_invalid_payloads_raise(self):
        cases = [
            "not-json",
            json.dumps({"index": 0}),
            json.dumps([{"index": 0, "fruit": "lemon"}]),
            json.dumps([{"index": 0, "fruit": "apple"}, {"index": 0, "fruit": "apple"}]),
            json.dumps([{"index": 5, "fruit": "apple"}]),
            json.dumps([{"index": None, "fruit": "apple", "box": [0.1, 0.1, 0.101, 0.5]}]),
            json.dumps([{"index": None, "fruit": "apple", "box": [-0.1, 0.1, 0.5, 0.5]}]),
        ]
        for payload in cases:
            with self.assertRaises(ValueError):
                apply_regions(payload, self.originals, 200, 100)


if __name__ == "__main__":
    unittest.main()
