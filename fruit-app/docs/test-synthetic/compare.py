"""Compare two Fructoscope checkpoints on the count-only stress test."""
import argparse
from collections import Counter
import csv
from pathlib import Path

from PIL import Image, ImageOps
from ultralytics import YOLO

FRUITS = ("apple", "banana", "orange", "pear")
ROOT = Path(__file__).resolve().parent


def evaluate(weights, target_rows):
    model = YOLO(str(weights))
    result_rows = []
    for row in target_rows:
        with Image.open(ROOT / "images" / row["image"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        result = model.predict(image, imgsz=640, conf=0.25, iou=0.50, verbose=False)[0]
        counts = Counter(
            model.names[int(class_id)].lower().split("_")[0]
            for class_id, box in zip(result.boxes.cls.tolist(), result.boxes.xyxy.tolist())
            if box[2] > box[0] and box[3] > box[1]
        )
        expected = {fruit: int(row[fruit]) for fruit in FRUITS}
        predicted = {fruit: counts[fruit] for fruit in FRUITS}
        result_rows.append({
            "image": row["image"], "model": weights.name,
            **{f"expected_{fruit}": expected[fruit] for fruit in FRUITS},
            **{f"predicted_{fruit}": predicted[fruit] for fruit in FRUITS},
            "exact": int(predicted == expected),
            "absolute_count_error": sum(abs(predicted[f] - expected[f]) for f in FRUITS),
        })
    hits = sum(row["exact"] for row in result_rows)
    error = sum(row["absolute_count_error"] for row in result_rows)
    print(f"{weights.name}: exact={hits}/{len(result_rows)}, total absolute count error={error}")
    return result_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, nargs=2)
    parser.add_argument("--out", type=Path, default=Path("results.csv"))
    args = parser.parse_args()
    with (ROOT / "expected_counts.csv").open(newline="", encoding="utf-8-sig") as file:
        targets = list(csv.DictReader(file))
    rows = [row for weights in args.weights for row in evaluate(weights, targets)]
    with args.out.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
