import json
import math
from collections import Counter

from storage import CLASSES

MAX_REGIONS = 300


def apply_regions(payload, originals, width, height):
    if not width or not height or len(payload) > 60_000:
        raise ValueError
    entries = json.loads(payload)
    if not isinstance(entries, list) or len(entries) > MAX_REGIONS:
        raise ValueError
    seen = set()
    detections = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError
        fruit = entry.get("fruit")
        if fruit not in CLASSES:
            raise ValueError
        index = entry.get("index")
        if index is None:
            box = entry.get("box")
            if not isinstance(box, list) or len(box) != 4 or any(
                type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1
                for value in box
            ):
                raise ValueError
            left, top, right, bottom = box
            if right - left < .005 or bottom - top < .005:
                raise ValueError
            detection = {
                "class": fruit,
                "box": [round(left * width, 1), round(top * height, 1),
                        round(right * width, 1), round(bottom * height, 1)],
                "confidence": None,
                "manual": True,
            }
        else:
            if type(index) is not int or not 0 <= index < len(originals) or index in seen:
                raise ValueError
            seen.add(index)
            detection = dict(originals[index])
            if detection["class"] != fruit:
                detection.update({"class": fruit, "confidence": None, "manual": True})
                detection.pop("appearance_prediction", None)
                detection.pop("appearance", None)
        detections.append(detection)
    totals = Counter(obj["class"] for obj in detections)
    return detections, {fruit: totals[fruit] for fruit in CLASSES}
