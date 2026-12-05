import argparse
import csv
import json
import platform
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from detector import select_device
from storage import CLASSES

BASE = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = BASE / "fruit_state_roboflow.pt"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
IOU_THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(10)]
CLASS_IDS = {"apple": 1, "banana": 2, "pear": 3, "orange": 4}


def normalize_class_name(label):
    name = str(label).strip().lower()
    if name == "green_orange":
        return "orange"
    fruit, _, state = name.rpartition("_")
    if fruit in CLASSES and state in ("normal", "damaged"):
        return fruit
    return name if name in CLASSES else None


def box_iou_matrix(boxes_a, boxes_b):
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def load_yolo_labels(label_path, width, height, yaml_names):
    boxes = []
    if not label_path.is_file():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        raw_name = yaml_names[cls_id] if isinstance(yaml_names, list) else yaml_names.get(cls_id, "")
        cls_name = normalize_class_name(raw_name)
        if cls_name is None:
            continue
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = max(0.0, (cx - bw / 2.0) * width)
        y1 = max(0.0, (cy - bh / 2.0) * height)
        x2 = min(float(width), (cx + bw / 2.0) * width)
        y2 = min(float(height), (cy + bh / 2.0) * height)
        if x2 > x1 and y2 > y1:
            boxes.append({"class": cls_name, "box": [x1, y1, x2, y2]})
    return boxes


def compute_ap_coco(preds, gts_by_image, iou_thr):
    total_gt = sum(len(v) for v in gts_by_image.values())
    if total_gt == 0:
        return None
    if not preds:
        return 0.0

    preds_sorted = sorted(preds, key=lambda x: x["confidence"], reverse=True)
    matched = {img: np.zeros(len(boxes), dtype=bool) for img, boxes in gts_by_image.items()}
    tp = np.zeros(len(preds_sorted), dtype=np.float64)
    fp = np.zeros(len(preds_sorted), dtype=np.float64)

    for idx, pred in enumerate(preds_sorted):
        gt_boxes = gts_by_image.get(pred["image"], [])
        if not gt_boxes:
            fp[idx] = 1.0
            continue
        ious = box_iou_matrix([pred["box"]], gt_boxes)[0]
        best_gt = int(np.argmax(ious))
        if ious[best_gt] >= iou_thr and not matched[pred["image"]][best_gt]:
            tp[idx] = 1.0
            matched[pred["image"]][best_gt] = True
        else:
            fp[idx] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / total_gt
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    recall_grid = np.linspace(0.0, 1.0, 101)
    ap = float(np.mean([mpre[np.searchsorted(mrec, r, side="left")] for r in recall_grid]))
    return ap


def match_at_threshold(preds, gts_by_image, iou_thr=0.50):
    tp = 0
    fp = 0
    total_gt = sum(len(v) for v in gts_by_image.values())
    matched = {img: np.zeros(len(boxes), dtype=bool) for img, boxes in gts_by_image.items()}
    for pred in sorted(preds, key=lambda x: x["confidence"], reverse=True):
        gt_boxes = gts_by_image.get(pred["image"], [])
        if not gt_boxes:
            fp += 1
            continue
        ious = box_iou_matrix([pred["box"]], gt_boxes)[0]
        best_gt = int(np.argmax(ious))
        if ious[best_gt] >= iou_thr and not matched[pred["image"]][best_gt]:
            tp += 1
            matched[pred["image"]][best_gt] = True
        else:
            fp += 1
    fn = total_gt - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "gt": total_gt,
        "pred": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def run_predict_on_image(model, image, imgsz, conf, device, class_map):
    start = time.perf_counter()
    res = model.predict(
        image,
        imgsz=imgsz,
        conf=conf,
        classes=list(class_map.keys()),
        device=device,
        verbose=False,
    )[0]
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    w, h = image.size
    dets = []
    for cls_id, score, box in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(), res.boxes.xyxy.tolist()):
        x1 = max(0.0, min(float(w), float(box[0])))
        y1 = max(0.0, min(float(h), float(box[1])))
        x2 = max(0.0, min(float(w), float(box[2])))
        y2 = max(0.0, min(float(h), float(box[3])))
        if x2 <= x1 or y2 <= y1:
            continue
        dets.append({
            "class": class_map[int(cls_id)],
            "confidence": round(float(score), 4),
            "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
        })
    dets.sort(key=lambda d: d["confidence"], reverse=True)
    return dets, elapsed_ms


def hardware_info(device):
    info = {
        "device": device,
        "os": platform.platform(),
        "cpu": platform.processor(),
    }
    try:
        import torch
        if device.startswith("cuda") and torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return info


def load_data_yaml(path):
    try:
        import yaml
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except ModuleNotFoundError:
        pass
    cfg = {}
    names_list = []
    names_dict = {}
    in_names = False
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if in_names:
            stripped = line.lstrip()
            if line.startswith(" ") or line.startswith("\t") or stripped.startswith("-"):
                if stripped.startswith("-"):
                    names_list.append(stripped[1:].strip().strip("'\""))
                elif ":" in stripped:
                    k, v = stripped.split(":", 1)
                    names_dict[int(k.strip())] = v.strip().strip("'\"")
                continue
            in_names = False
        if ":" in line:
            k, v = line.split(":", 1)
            key = k.strip()
            val = v.strip().strip("'\"")
            if key == "names" and not val:
                in_names = True
            else:
                cfg[key] = val
    if names_list:
        cfg["names"] = names_list
    elif names_dict:
        cfg["names"] = names_dict
    return cfg


def evaluate_dataset(weights_path, data_yaml_path, split, imgsz, conf, iou, device):
    from ultralytics import YOLO

    data_yaml_path = data_yaml_path.resolve()
    cfg = load_data_yaml(data_yaml_path)
    base_dir = Path(cfg["path"]) if "path" in cfg else data_yaml_path.parent
    if not base_dir.is_absolute():
        base_dir = (data_yaml_path.parent / base_dir).resolve()
    images_dir = (base_dir / cfg[split]).resolve()
    labels_dir = images_dir.parent / "labels"
    yaml_names = cfg["names"]

    dev = select_device(device)
    model = YOLO(str(weights_path))
    class_map = {}
    for idx, label in model.names.items():
        norm = normalize_class_name(label)
        if norm is not None:
            class_map[int(idx)] = norm

    image_paths = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not image_paths:
        raise SystemExit(f"Изображения не найдены в {images_dir}")

    with Image.open(image_paths[0]) as first_img:
        run_predict_on_image(model, ImageOps.exif_transpose(first_img).convert("RGB"), imgsz, conf, dev, class_map)

    gts_by_class = {c: {} for c in CLASSES}
    preds_work_by_class = {c: [] for c in CLASSES}
    preds_map_by_class = {c: [] for c in CLASSES}
    latencies = []
    abs_errors_per_image = []
    total_count_errors = []
    exact_matches = 0
    neg_images = 0

    for img_path in image_paths:
        with Image.open(img_path) as src:
            image = ImageOps.exif_transpose(src).convert("RGB")
        w, h = image.size
        label_path = labels_dir / f"{img_path.stem}.txt"
        gt_objs = load_yolo_labels(label_path, w, h, yaml_names)
        if not gt_objs:
            neg_images += 1
        for c in CLASSES:
            gts_by_class[c][img_path.name] = [o["box"] for o in gt_objs if o["class"] == c]

        dets_all, _ = run_predict_on_image(model, image, imgsz, 0.001, dev, class_map)
        dets_work, elapsed_ms = run_predict_on_image(model, image, imgsz, conf, dev, class_map)
        latencies.append(elapsed_ms)

        for d in dets_all:
            preds_map_by_class[d["class"]].append({
                "image": img_path.name,
                "box": d["box"],
                "confidence": d["confidence"],
            })
        for d in dets_work:
            preds_work_by_class[d["class"]].append({
                "image": img_path.name,
                "box": d["box"],
                "confidence": d["confidence"],
            })

        gt_counts = Counter(o["class"] for o in gt_objs)
        pred_counts = Counter(d["class"] for d in dets_work)
        per_class_err = sum(abs(pred_counts[c] - gt_counts[c]) for c in CLASSES)
        abs_errors_per_image.append(per_class_err)
        total_count_errors.append(abs(sum(pred_counts.values()) - sum(gt_counts.values())))
        if all(pred_counts[c] == gt_counts[c] for c in CLASSES):
            exact_matches += 1

    per_class = {}
    ap50_values = []
    ap5095_values = []
    for c in CLASSES:
        stats = match_at_threshold(preds_work_by_class[c], gts_by_class[c], iou_thr=iou)
        aps = [compute_ap_coco(preds_map_by_class[c], gts_by_class[c], thr) for thr in IOU_THRESHOLDS]
        valid_aps = [v for v in aps if v is not None]
        ap50 = aps[0] if aps[0] is not None else 0.0
        ap5095 = float(np.mean(valid_aps)) if valid_aps else 0.0
        if aps[0] is not None:
            ap50_values.append(ap50)
            ap5095_values.append(ap5095)
        stats["ap50"] = round(ap50, 4)
        stats["ap50_95"] = round(ap5095, 4)
        per_class[c] = stats

    macro_f1 = round(sum(per_class[c]["f1"] for c in CLASSES) / len(CLASSES), 4)
    try:
        dataset_label = data_yaml_path.relative_to(BASE).as_posix()
    except ValueError:
        dataset_label = data_yaml_path.name
    report = {
        "weights": weights_path.name,
        "dataset": dataset_label,
        "split": split,
        "num_images": len(image_paths),
        "num_negative_images": neg_images,
        "settings": {"imgsz": imgsz, "conf": conf, "iou": iou},
        "hardware": hardware_info(dev),
        "latency_ms": {
            "mean": round(statistics.mean(latencies), 2),
            "median": round(statistics.median(latencies), 2),
        },
        "overall": {
            "mAP50": round(float(np.mean(ap50_values)), 4) if ap50_values else 0.0,
            "mAP50_95": round(float(np.mean(ap5095_values)), 4) if ap5095_values else 0.0,
            "macro_f1": macro_f1,
            "count_mae_per_image": round(float(np.mean(abs_errors_per_image)), 4),
            "total_count_mae": round(float(np.mean(total_count_errors)), 4),
            "exact_count_images": exact_matches,
        },
        "per_class": per_class,
    }
    return report


def predict_directory(weights_path, images_dir, imgsz, conf, device, out_json, out_csv):
    from ultralytics import YOLO

    dev = select_device(device)
    model = YOLO(str(weights_path))
    class_map = {}
    for idx, label in model.names.items():
        norm = normalize_class_name(label)
        if norm is not None:
            class_map[int(idx)] = norm

    image_paths = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not image_paths:
        raise SystemExit(f"Изображения не найдены в {images_dir}")

    results = []
    latencies = []
    det_id = 0
    for image_id, img_path in enumerate(image_paths, start=1):
        with Image.open(img_path) as src:
            image = ImageOps.exif_transpose(src).convert("RGB")
        dets, elapsed_ms = run_predict_on_image(model, image, imgsz, conf, dev, class_map)
        latencies.append(elapsed_ms)
        enriched = []
        for d in dets:
            det_id += 1
            enriched.append({
                "id": det_id,
                "image": img_path.name,
                "class_id": CLASS_IDS[d["class"]],
                "class": d["class"],
                "confidence": d["confidence"],
                "box": d["box"],
            })
        totals = Counter(d["class"] for d in enriched)
        counts = {c: totals[c] for c in CLASSES}
        results.append({
            "id": image_id,
            "image": img_path.name,
            "width": image.width,
            "height": image.height,
            "latency_ms": round(elapsed_ms, 2),
            "counts": counts,
            "detections": enriched,
        })

    payload = {
        "weights": weights_path.name,
        "settings": {"imgsz": imgsz, "conf": conf},
        "class_ids": CLASS_IDS,
        "hardware": hardware_info(dev),
        "num_images": len(results),
        "mean_latency_ms": round(statistics.mean(latencies), 2),
        "predictions": results,
    }
    if out_json:
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if out_csv:
        with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "image", *CLASSES, "class_id", "class", "confidence", "xmin", "ymin", "xmax", "ymax"])
            for item in results:
                prefix = [item["id"], item["image"], *(item["counts"][c] for c in CLASSES)]
                if not item["detections"]:
                    writer.writerow([*prefix, "", "", "", "", "", "", ""])
                for d in item["detections"]:
                    writer.writerow([*prefix, d["class_id"], d["class"], d["confidence"], *d["box"]])
    return payload


def main():
    parser = argparse.ArgumentParser(description="Оценка качества модели Фруктоскоп и пакетный инференс.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--data", type=Path, help="Путь к data.yaml для расчёта метрик.")
    parser.add_argument("--split", default="test", help="Раздел в data.yaml (val или test).")
    parser.add_argument("--predict-dir", type=Path, help="Папка с фотографиями для пакетного предсказания.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--out-csv", type=Path)
    args = parser.parse_args()

    if args.data:
        report = evaluate_dataset(args.weights, args.data, args.split, args.imgsz, args.conf, args.iou, args.device)
        text = json.dumps(report, ensure_ascii=False, indent=2)
        if args.out_json:
            args.out_json.write_text(text, encoding="utf-8")
        print(text)
    elif args.predict_dir:
        payload = predict_directory(
            args.weights, args.predict_dir, args.imgsz, args.conf, args.device, args.out_json, args.out_csv
        )
        print(f"Обработано изображений: {payload['num_images']}, среднее время: {payload['mean_latency_ms']} мс")
    else:
        parser.error("Укажите --data для оценки или --predict-dir для предсказания.")


if __name__ == "__main__":
    main()
