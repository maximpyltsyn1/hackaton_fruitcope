import json
import os
import secrets
from collections import Counter
from datetime import datetime
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from sqlite3 import Error as DatabaseError
from threading import Lock

from flask import Flask, Response, abort, redirect, render_template, request, url_for
from PIL import Image, ImageOps, UnidentifiedImageError

from appearance_model import load_appearance_model
from detector import DEFAULT_IMGSZ, ModelClassError, analyze, draw_preview, warmup_model
from nutrition import calculate_scene_kbzhu
from region_edits import apply_regions
from storage import (
    CLASSES,
    delete_scan,
    export_csv,
    export_json,
    get_fruit_totals,
    initialize,
    list_scans,
    load_draft,
    load_draft_image,
    load_draft_original,
    load_scan,
    load_scan_image,
    promote_draft_to_scan,
    save_draft,
)
from ui import FRUITS

BASE = Path(__file__).resolve().parent
DATABASE = Path(os.environ.get("FRUIT_DB", BASE / "data" / "scans.sqlite3"))
DEFAULT_WEIGHTS = BASE / "fruit_state_roboflow.pt"
if not DEFAULT_WEIGHTS.is_file():
    DEFAULT_WEIGHTS = BASE / "best.pt"
LEGACY_WEIGHTS = BASE / "fruit_model.pt"
if not DEFAULT_WEIGHTS.is_file() and LEGACY_WEIGHTS.is_file():
    DEFAULT_WEIGHTS = LEGACY_WEIGHTS
WEIGHTS = Path(os.environ.get("FRUIT_WEIGHTS", DEFAULT_WEIGHTS)).resolve()
APPEARANCE_WEIGHTS = os.environ.get("FRUIT_APPEARANCE_WEIGHTS")
DEMO = BASE / "assets" / "demo.jpg"
THRESHOLD = 0.25
default_image_size = 640 if WEIGHTS.name == "fruit_state_roboflow.pt" else DEFAULT_IMGSZ
IMGSZ = int(os.environ.get("FRUIT_IMGSZ", default_image_size))
MAX_PHOTO = 20 * 1024 * 1024
MAX_COUNT = 999
APPEARANCE_LABELS = {
    "no_visible_defects": "Без видимых дефектов",
    "visible_damage": "Есть пятна или повреждения",
    "unable_to_assess": "Не удалось оценить",
}
app = Flask(__name__, static_folder="assets", static_url_path="/assets")
app.config["MAX_CONTENT_LENGTH"] = MAX_PHOTO + 64 * 1024
app.jinja_env.globals["fruits"] = FRUITS
inference_lock = Lock()


@lru_cache(maxsize=1)
def model_for(path, modified_at):
    from ultralytics import YOLO

    model = YOLO(path)
    try:
        warmup_model(model, imgsz=IMGSZ)
    except Exception:
        pass
    return model


def setup_database():
    initialize(DATABASE)


def format_record(row):
    counts = json.loads(row["counts"])
    keys = row.keys()
    return {
        "filename": row["filename"],
        "date": datetime.fromisoformat(row["created_at"]).strftime("%d.%m.%Y · %H:%M"),
        "counts": counts,
        "total": sum(counts.values()),
        "notes": row["notes"] if "notes" in keys else None,
        "latency_ms": row["latency_ms"] if "latency_ms" in keys else None,
    }


def find_draft(token):
    draft = load_draft(DATABASE, token)
    if draft is None:
        abort(404)
    return draft


def render_result(row, *, token=None, scan_id=None, counts=None, detections=None,
                  notes="", count_error=None, appearance_error=None, region_error=None, region_payload=""):
    record = format_record(row)
    if counts is not None:
        record.update(counts=counts, total=sum(counts.values()))
    if detections is None:
        detections = json.loads(row["detections"])
    model_counts = Counter(obj["class"] for obj in detections)
    original_size = (row["original_width"], row["original_height"]) if token else (None, None)
    return render_template(
        "result.html",
        page="history" if scan_id is not None else "scan",
        result=record,
        detections=detections,
        corrected=any(record["counts"].get(name, 0) != model_counts[name] for name in CLASSES),
        kbzhu=calculate_scene_kbzhu(record["counts"]),
        image_url=url_for("draft_image", token=token) if token else url_for("saved_image", scan_id=scan_id),
        token=token,
        scan_id=scan_id,
        notes=notes,
        count_error=count_error,
        appearance_error=appearance_error,
        appearance_labels=APPEARANCE_LABELS,
        max_count=MAX_COUNT,
        original_size=original_size,
        region_error=region_error,
        region_payload=region_payload,
    )


@app.get("/")
def home():
    return render_template("index.html", page="scan", demo_available=DEMO.exists())


@app.post("/analyze")
def run_detection():
    photo = request.files.get("photo")
    if request.form.get("demo") == "1" and DEMO.exists():
        filename, contents = "Пример — яблоко.jpg", DEMO.read_bytes()
    elif photo and photo.filename:
        filename, contents = Path(photo.filename).name[:240], photo.read(MAX_PHOTO + 1)
    else:
        return render_template("index.html", page="scan", demo_available=DEMO.exists(),
                               error="Выберите фотографию."), 400
    if len(contents) > MAX_PHOTO:
        abort(413)
    if not WEIGHTS.is_file():
        return render_template("index.html", page="scan", demo_available=DEMO.exists(),
                               error=f"Не найден файл весов {WEIGHTS.name}. "
                                     "Проверьте файлы проекта или настройку FRUIT_WEIGHTS."), 503
    appearance_model = None
    if APPEARANCE_WEIGHTS:
        path = Path(APPEARANCE_WEIGHTS).resolve()
        try:
            appearance_model = load_appearance_model(path, path.stat().st_mtime_ns)
        except (OSError, RuntimeError, ValueError):
            return render_template("index.html", page="scan", demo_available=DEMO.exists(),
                                   error="Не удалось загрузить модель оценки внешнего вида."), 503
    try:
        with inference_lock:
            model = model_for(str(WEIGHTS), WEIGHTS.stat().st_mtime_ns)
            image, counts, detections, latency_ms, source_size = analyze(
                model, contents, THRESHOLD, imgsz=IMGSZ, appearance_model=appearance_model,
                include_source_size=True,
            )
    except ModelClassError as error:
        return render_template("index.html", page="scan", demo_available=DEMO.exists(),
                               error=f"{error} Проверьте имена классов в файле весов."), 422
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError):
        return render_template("index.html", page="scan", demo_available=DEMO.exists(),
                               error="Проверьте файл фотографии и веса модели. Поддерживаются JPEG и PNG."), 400

    token = secrets.token_urlsafe(24)
    save_draft(DATABASE, token, filename, WEIGHTS.name, THRESHOLD, image, counts, detections,
               latency_ms=latency_ms, original=contents, original_size=source_size)
    return redirect(url_for("draft_result", token=token), code=303)


@app.get("/preview/<token>")
def draft_result(token):
    draft = find_draft(token)
    if draft["scan_id"] is not None:
        return redirect(url_for("saved_result", scan_id=draft["scan_id"]))
    return render_result(draft, token=token)


@app.get("/preview/<token>/image")
def draft_image(token):
    data, mime = load_draft_image(DATABASE, token)
    if data is None:
        abort(404)
    return Response(data, mimetype=mime, headers={"Cache-Control": "private, max-age=3600"})


@app.get("/preview/<token>/original")
def draft_original(token):
    original = load_draft_original(DATABASE, token)
    if not original:
        abort(404)
    with Image.open(BytesIO(original)) as image:
        data = draw_preview(ImageOps.exif_transpose(image).convert("RGB"), [])
    return Response(data, mimetype="image/jpeg", headers={"Cache-Control": "private, no-store"})


@app.post("/preview/<token>/save")
def save_result(token):
    draft = find_draft(token)
    if draft["scan_id"] is not None:
        return redirect(url_for("saved_result", scan_id=draft["scan_id"]), code=303)

    notes = request.form.get("notes", "")[:500]
    detections = json.loads(draft["detections"])
    current_order = request.form.get("appearance_order") == "current"
    appearance_error = None

    def apply_appearance(objects):
        for index, detection in enumerate(objects, start=1):
            appearance = request.form.get(f"appearance_{index}")
            if appearance in APPEARANCE_LABELS:
                detection["appearance"] = appearance
            elif appearance:
                return "Выберите одну из предложенных отметок внешнего вида."
            elif appearance == "":
                detection.pop("appearance", None)

    if not current_order:
        appearance_error = apply_appearance(detections)

    values = {name: request.form.get(f"count_{name}") for name in CLASSES}
    counts = None
    count_error = None
    region_payload = request.form.get("region_edits", "")
    preview_image = None
    if region_payload:
        try:
            edited, counts = apply_regions(
                region_payload, detections, draft["original_width"], draft["original_height"],
            )
            original = load_draft_original(DATABASE, token)
            if current_order:
                appearance_error = apply_appearance(edited)
            if not original or appearance_error:
                raise ValueError
            with Image.open(BytesIO(original)) as image:
                preview_image = draw_preview(ImageOps.exif_transpose(image).convert("RGB"), edited)
        except (ValueError, OSError, TypeError):
            return render_result(
                draft, token=token, detections=detections, notes=notes, region_payload=region_payload,
                region_error="Не удалось сохранить правку рамок. Проверьте изменения и повторите.", 
            ), 400
        detections = edited
    elif any(value is not None for value in values.values()):
        if any(value is None or not value.isascii() or not value.isdecimal()
               or len(value) > len(str(MAX_COUNT)) for value in values.values()):
            count_error = f"Укажите целое число от 0 до {MAX_COUNT} для каждого фрукта."
        else:
            counts = {name: int(value) for name, value in values.items()}

    if current_order and not region_payload:
        appearance_error = apply_appearance(detections)
    if count_error or appearance_error:
        return render_result(
            draft, token=token, counts=counts, detections=detections, notes=notes,
            count_error=count_error, appearance_error=appearance_error,
        ), 400

    if request.form.get("action") == "preview" and not region_payload:
        return render_result(draft, token=token, counts=counts, detections=detections, notes=notes)

    scan_id = promote_draft_to_scan(DATABASE, token, notes=notes, counts=counts, detections=detections,
                                    preview_image=preview_image)
    if scan_id is None:
        abort(404)
    return redirect(url_for("saved_result", scan_id=scan_id), code=303)


BAG_MILESTONES = (1, 2, 25, 50, 100, 250, 500, 1000)


def bag_visual_count(count):
    total = int(count or 0)
    shown = 0
    for threshold in BAG_MILESTONES:
        if total >= threshold:
            shown += 1
        else:
            break
    return shown


def build_fruit_bags(totals):
    bags = []
    for key, (plural, singular, color) in FRUITS.items():
        count = int(totals.get(key, 0))
        visual = bag_visual_count(count)
        next_goal = next((m for m in BAG_MILESTONES if count < m), None)
        bags.append({
            "key": key,
            "plural": plural,
            "singular": singular,
            "color": color,
            "count": count,
            "visual": visual,
            "next_goal": next_goal,
        })
    return bags


@app.get("/history")
def history():
    records = [dict(format_record(row), id=row["id"]) for row in list_scans(DATABASE)]
    fruit_bags = build_fruit_bags(get_fruit_totals(DATABASE))
    return render_template("history.html", page="history", records=records, fruit_bags=fruit_bags)


@app.get("/history/<int:scan_id>")
def saved_result(scan_id):
    row = load_scan(DATABASE, scan_id)
    if row is None:
        abort(404)
    return render_result(row, scan_id=scan_id)


@app.get("/history/<int:scan_id>/image")
def saved_image(scan_id):
    data, mime = load_scan_image(DATABASE, scan_id)
    if data is None:
        abort(404)
    return Response(data, mimetype=mime, headers={"Cache-Control": "private, max-age=3600"})


@app.post("/history/<int:scan_id>/delete")
def remove_scan(scan_id):
    if not delete_scan(DATABASE, scan_id):
        abort(404)
    return redirect(url_for("history"), code=303)


@app.get("/history/export.csv")
@app.get("/history/<int:scan_id>/export.csv")
def csv_file(scan_id=None):
    if scan_id is not None and load_scan(DATABASE, scan_id) is None:
        abort(404)
    name = f"fruit-scan-{scan_id}.csv" if scan_id is not None else "fruit-history.csv"
    return Response(export_csv(DATABASE, scan_id), content_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.get("/history/export.json")
@app.get("/history/<int:scan_id>/export.json")
def json_file(scan_id=None):
    if scan_id is not None and load_scan(DATABASE, scan_id) is None:
        abort(404)
    name = f"fruit-scan-{scan_id}.json" if scan_id is not None else "fruit-history.json"
    return Response(export_json(DATABASE, scan_id), content_type="application/json; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.errorhandler(404)
@app.errorhandler(413)
@app.errorhandler(DatabaseError)
def handle_error(error):
    code = getattr(error, "code", 500)
    messages = {
        404: "Эта запись недоступна.",
        413: "Файл слишком большой. Максимальный размер — 20 МБ.",
        500: "Не удалось открыть базу данных. Проверьте права на папку data.",
    }
    return render_template("index.html", page="scan", demo_available=DEMO.exists(),
                           error=messages[code]), code


if __name__ == "__main__":
    setup_database()
    print("Фруктоскоп открыт на http://127.0.0.1:8501", flush=True)
    app.run(host="127.0.0.1", port=8501, threaded=True)
