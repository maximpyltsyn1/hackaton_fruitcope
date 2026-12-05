from collections import Counter
from io import BytesIO
from pathlib import Path
import time

from PIL import Image, ImageDraw, ImageFont, ImageOps
from PIL.Image import open as open_image

from appearance_model import rate_appearance
from storage import CLASSES
from ui import FRUITS

LABEL_FONT = Path(__file__).with_name("assets") / "DejaVuSans-Bold.ttf"
DEFAULT_IMGSZ = 320
STATE_PREDICTIONS = {
    "normal": "no_visible_defects",
    "damaged": "visible_damage",
}


class ModelClassError(ValueError):
    pass


def select_device(preferred=None):
    if preferred not in (None, "", "auto"):
        return str(preferred)
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass
    return "cpu"


def warmup_model(model, imgsz=DEFAULT_IMGSZ, device=None):
    dev = select_device(device)
    dummy = Image.new("RGB", (imgsz, imgsz), (0, 0, 0))
    model.predict(dummy, imgsz=imgsz, device=dev, verbose=False)


def draw_preview(image, detections):
    original_width, original_height = image.size
    preview = image.copy()
    preview.thumbnail((1100, 820), Image.Resampling.LANCZOS)
    width, height = preview.size
    scale_x = width / original_width
    scale_y = height / original_height

    if detections:
        draw = ImageDraw.Draw(preview)
        font_size = max(11, min(22, round(min(width, height) * 0.035)))
        font = ImageFont.truetype(str(LABEL_FONT), font_size)
        line_width = max(1, round(font_size / 7))
        padding = max(2, round(font_size / 5))
        for number, obj in reversed(list(enumerate(detections, start=1))):
            _, _, color = FRUITS[obj["class"]]
            x1, y1, x2, y2 = obj["box"]
            x1 = max(0, min(width - 1, round(x1 * scale_x)))
            x2 = max(x1, min(width - 1, round(x2 * scale_x)))
            y1 = max(0, min(height - 1, round(y1 * scale_y)))
            y2 = max(y1, min(height - 1, round(y2 * scale_y)))
            draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
            label = str(number)
            label_height = font_size + padding * 2
            label_width = max(label_height, round(draw.textlength(label, font=font)) + padding * 2)
            left = min(x1 + line_width, max(0, width - label_width))
            top = min(y1 + line_width, max(0, height - label_height))
            draw.rounded_rectangle(
                (left, top, left + label_width, top + label_height),
                radius=label_height // 2, fill=color, outline="#172216", width=1,
            )
            draw.text((left + label_width / 2, top + label_height / 2), label,
                      anchor="mm", fill="#172216", font=font)

    output = BytesIO()
    preview.save(output, format="JPEG", quality=88)
    return output.getvalue()


def analyze(model, contents, threshold, imgsz=DEFAULT_IMGSZ, device=None, appearance_model=None,
            include_source_size=False):
    with open_image(BytesIO(contents), formats=["JPEG", "PNG"]) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    orig_w, orig_h = image.size

    names = {}
    states = {}
    for index, label in model.names.items():
        name = label.strip().lower()
        if name == "green_orange":
            name = "orange"
        fruit, _, state = name.rpartition("_")
        if fruit in CLASSES and state in STATE_PREDICTIONS:
            name = fruit
            states[index] = STATE_PREDICTIONS[state]
        if name in CLASSES:
            names[index] = name
    class_ids = list(names)
    missing = set(CLASSES) - set(names.values())
    if missing:
        raise ModelClassError(f"В модели отсутствуют классы: {', '.join(sorted(missing))}.")

    dev = select_device(device)
    start = time.perf_counter()
    result = model.predict(
        image,
        imgsz=imgsz,
        conf=threshold,
        classes=class_ids,
        device=dev,
        verbose=False,
    )[0]
    boxes = result.boxes
    detections = []
    for index, score, box in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()):
        x1 = max(0.0, min(float(orig_w), float(box[0])))
        y1 = max(0.0, min(float(orig_h), float(box[1])))
        x2 = max(0.0, min(float(orig_w), float(box[2])))
        y2 = max(0.0, min(float(orig_h), float(box[3])))
        if x2 <= x1 or y2 <= y1:
            continue
        detection = {
            "class": names[int(index)],
            "confidence": round(max(0.0, min(1.0, float(score))), 4),
            "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
        }
        if int(index) in states:
            detection["appearance_prediction"] = states[int(index)]
        detections.append(detection)
    detections.sort(key=lambda obj: obj["confidence"], reverse=True)
    if appearance_model is not None and detections:
        unrated = [obj for obj in detections if "appearance_prediction" not in obj]
        rate_appearance(appearance_model, image, unrated)
    latency_ms = round((time.perf_counter() - start) * 1000.0, 1)

    totals = Counter(obj["class"] for obj in detections)
    counts = {name: totals[name] for name in CLASSES}
    result = (draw_preview(image, detections), counts, detections, latency_ms)
    return (*result, image.size) if include_source_size else result
