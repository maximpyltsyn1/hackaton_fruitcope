import sys
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from nutrition import DEFAULT_FRUIT_WEIGHTS_G, NUTRITION_PER_100G, calculate_scene_kbzhu


class NutritionTests(unittest.TestCase):
    def test_default_weights_and_source(self):
        result = calculate_scene_kbzhu({"apple": 2, "banana": 1, "orange": 0, "pear": 0})
        self.assertEqual(len(result["rows"]), 2)
        self.assertEqual(result["source"]["url"], "https://fdc.nal.usda.gov/")
        expected_apple_g = DEFAULT_FRUIT_WEIGHTS_G["apple"] * 2
        self.assertEqual(result["rows"][0]["portion_g"], expected_apple_g)
        self.assertEqual(result["rows"][0]["per_100g"]["kcal"], NUTRITION_PER_100G["apple"]["kcal"])
        self.assertGreater(result["total"]["kcal"], 0)

    def test_custom_weights(self):
        result = calculate_scene_kbzhu({"apple": 1}, weights_per_fruit_g={"apple": 100.0})
        self.assertEqual(result["rows"][0]["kcal"], 52.0)
        self.assertEqual(result["total"]["kcal"], 52.0)

    def test_empty_counts(self):
        result = calculate_scene_kbzhu({"apple": 0, "banana": 0, "orange": 0, "pear": 0})
        self.assertEqual(result["rows"], [])
        self.assertEqual(result["total"]["kcal"], 0.0)


if __name__ == "__main__":
    unittest.main()
