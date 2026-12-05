import csv
import io
import json
import re
import shutil
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime
from pathlib import Path

CLASSES = ("apple", "banana", "orange", "pear")

SCAN_META_COLS = (
    "id, created_at, filename, model, threshold, image_path, counts, detections, notes, latency_ms"
)
DRAFT_META_COLS = (
    "token, created_at, filename, model, threshold, image_path, counts, detections, scan_id, latency_ms, "
    "original_width, original_height"
)


def connect(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    return db


def _ensure_columns(db, table, columns):
    existing = {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}
    for name, ddl in columns.items():
        if name not in existing:
            db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")


def initialize(path):
    db_path = Path(path)
    (db_path.parent / "images").mkdir(parents=True, exist_ok=True)
    (db_path.parent / "drafts").mkdir(parents=True, exist_ok=True)
    with closing(connect(db_path)) as db, db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY,
                created_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                model TEXT NOT NULL,
                threshold REAL NOT NULL,
                image BLOB NOT NULL DEFAULT X'',
                image_path TEXT,
                counts TEXT NOT NULL,
                detections TEXT NOT NULL,
                notes TEXT,
                latency_ms REAL,
                apple_count INTEGER NOT NULL DEFAULT 0,
                banana_count INTEGER NOT NULL DEFAULT 0,
                orange_count INTEGER NOT NULL DEFAULT 0,
                pear_count INTEGER NOT NULL DEFAULT 0
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS drafts (
                token TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                model TEXT NOT NULL,
                threshold REAL NOT NULL,
                image BLOB NOT NULL DEFAULT X'',
                image_path TEXT,
                counts TEXT NOT NULL,
                detections TEXT NOT NULL,
                scan_id INTEGER,
                latency_ms REAL
            )
        """)
        _ensure_columns(db, "scans", {
            "image_path": "TEXT",
            "notes": "TEXT",
            "latency_ms": "REAL",
            "apple_count": "INTEGER NOT NULL DEFAULT 0",
            "banana_count": "INTEGER NOT NULL DEFAULT 0",
            "orange_count": "INTEGER NOT NULL DEFAULT 0",
            "pear_count": "INTEGER NOT NULL DEFAULT 0",
        })
        _ensure_columns(db, "drafts", {
            "image_path": "TEXT",
            "latency_ms": "REAL",
            "original": "BLOB NOT NULL DEFAULT X''",
            "original_width": "INTEGER",
            "original_height": "INTEGER",
        })
        legacy = db.execute(
            "SELECT id, counts FROM scans WHERE apple_count = 0 AND banana_count = 0 AND orange_count = 0 AND pear_count = 0"
        ).fetchall()
        for row in legacy:
            try:
                c = json.loads(row["counts"])
            except Exception:
                continue
            vals = tuple(int(c.get(name, 0) or 0) for name in CLASSES)
            if any(vals):
                db.execute(
                    "UPDATE scans SET apple_count = ?, banana_count = ?, orange_count = ?, pear_count = ? WHERE id = ?",
                    (*vals, row["id"]),
                )


def _safe_stem(filename):
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename or "scan").stem).strip("._")
    return (stem or "scan")[:48]


def _guess_ext_and_mime(data):
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png", "image/png"
    return ".jpg", "image/jpeg"


def resolve_image_path(db_path, stored_path):
    if not stored_path:
        return None
    p = Path(stored_path)
    return p if p.is_absolute() else Path(db_path).parent / p


def write_image_file(db_path, subdir, stem, data):
    ext, _ = _guess_ext_and_mime(data)
    target_dir = Path(db_path).parent / subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    file_path = target_dir / f"{stem}{ext}"
    file_path.write_bytes(data)
    return f"{subdir}/{file_path.name}"


def read_image_payload(db_path, row):
    stored_path = row["image_path"] if "image_path" in row.keys() else None
    if stored_path:
        file_path = resolve_image_path(db_path, stored_path)
        if file_path is not None and file_path.is_file():
            data = file_path.read_bytes()
            _, mime = _guess_ext_and_mime(data)
            return data, mime
    blob = row["image"] if "image" in row.keys() else None
    if blob:
        _, mime = _guess_ext_and_mime(blob)
        return blob, mime
    return None, None


def save_draft(path, token, filename, model, threshold, image_bytes, counts, detections, latency_ms=None,
               original=b"", original_size=(None, None)):
    image_path = write_image_file(path, "drafts", token, image_bytes)
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    expired_paths = []
    with closing(connect(path)) as db, db:
        expired = db.execute(
            "SELECT image_path FROM drafts WHERE julianday(created_at) < julianday('now', '-1 day')"
        ).fetchall()
        expired_paths = [r["image_path"] for r in expired if r["image_path"]]
        db.execute("DELETE FROM drafts WHERE julianday(created_at) < julianday('now', '-1 day')")
        db.execute(
            """INSERT INTO drafts
               (token, created_at, filename, model, threshold, image, image_path, counts, detections, latency_ms,
                original, original_width, original_height)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (token, now, filename, model, threshold, b"", image_path,
             json.dumps(counts), json.dumps(detections), latency_ms, original, *original_size),
        )
    for rel in expired_paths:
        p = resolve_image_path(path, rel)
        if p is not None:
            p.unlink(missing_ok=True)


def load_draft(path, token):
    with closing(connect(path)) as db:
        return db.execute(f"SELECT {DRAFT_META_COLS} FROM drafts WHERE token = ?", (token,)).fetchone()


def load_draft_image(path, token):
    with closing(connect(path)) as db:
        row = db.execute("SELECT image_path, image FROM drafts WHERE token = ?", (token,)).fetchone()
    if row is None:
        return None, None
    return read_image_payload(path, row)


def load_draft_original(path, token):
    with closing(connect(path)) as db:
        row = db.execute("SELECT original FROM drafts WHERE token = ? AND scan_id IS NULL", (token,)).fetchone()
    return row["original"] if row is not None else b""


def promote_draft_to_scan(path, token, notes=None, counts=None, detections=None, preview_image=None):
    clean_notes = (notes or "").strip()[:500] or None
    with closing(connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            "SELECT token, created_at, filename, model, threshold, image, image_path, counts, detections, scan_id, latency_ms "
            "FROM drafts WHERE token = ?",
            (token,),
        ).fetchone()
        if row is None:
            return None
        if row["scan_id"] is not None:
            return row["scan_id"]

        stem = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}_{_safe_stem(row['filename'])}"
        final_image_path = None
        draft_file = resolve_image_path(path, row["image_path"])
        if preview_image is not None:
            final_image_path = write_image_file(path, "images", stem, preview_image)
        elif draft_file is not None and draft_file.is_file():
            target_dir = Path(path).parent / "images"
            target_dir.mkdir(parents=True, exist_ok=True)
            dest = target_dir / f"{stem}{draft_file.suffix or '.jpg'}"
            shutil.move(str(draft_file), str(dest))
            final_image_path = f"images/{dest.name}"
        elif row["image"]:
            final_image_path = write_image_file(path, "images", stem, row["image"])

        stored_counts = row["counts"] if counts is None else json.dumps(counts)
        stored_detections = row["detections"] if detections is None else json.dumps(detections)
        parsed_counts = json.loads(stored_counts)
        fruit_vals = tuple(int(parsed_counts.get(name, 0) or 0) for name in CLASSES)
        cursor = db.execute(
            """INSERT INTO scans
               (created_at, filename, model, threshold, image, image_path, counts, detections, notes, latency_ms,
                apple_count, banana_count, orange_count, pear_count)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (row["created_at"], row["filename"], row["model"], row["threshold"],
             b"", final_image_path, stored_counts, stored_detections, clean_notes, row["latency_ms"],
             *fruit_vals),
        )
        scan_id = cursor.lastrowid
        db.execute(
            "UPDATE drafts SET scan_id = ?, image_path = ?, original = X'' WHERE token = ?",
            (scan_id, final_image_path, token),
        )
    if preview_image is not None and draft_file is not None:
        draft_file.unlink(missing_ok=True)
    return scan_id


def save_scan(path, filename, model, threshold, image, counts, detections, notes=None, latency_ms=None):
    stem = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}_{_safe_stem(filename)}"
    image_path = write_image_file(path, "images", stem, image)
    clean_notes = (notes or "").strip()[:500] or None
    fruit_vals = tuple(int(counts.get(name, 0) or 0) for name in CLASSES)
    with closing(connect(path)) as db, db:
        cursor = db.execute(
            """INSERT INTO scans
               (created_at, filename, model, threshold, image, image_path, counts, detections, notes, latency_ms,
                apple_count, banana_count, orange_count, pear_count)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (datetime.now().astimezone().isoformat(timespec="seconds"),
             filename, model, threshold, b"", image_path,
             json.dumps(counts), json.dumps(detections), clean_notes, latency_ms,
             *fruit_vals),
        )
        return cursor.lastrowid


def get_fruit_totals(path):
    with closing(connect(path)) as db:
        row = db.execute(
            """SELECT
                   COALESCE(SUM(apple_count), 0) AS apple,
                   COALESCE(SUM(banana_count), 0) AS banana,
                   COALESCE(SUM(orange_count), 0) AS orange,
                   COALESCE(SUM(pear_count), 0) AS pear
               FROM scans"""
        ).fetchone()
    return {name: int(row[name]) for name in CLASSES}


def list_scans(path):
    with closing(connect(path)) as db:
        return db.execute(
            "SELECT id, created_at, filename, counts, notes FROM scans ORDER BY id DESC"
        ).fetchall()


def load_scan(path, scan_id):
    with closing(connect(path)) as db:
        return db.execute(f"SELECT {SCAN_META_COLS} FROM scans WHERE id = ?", (scan_id,)).fetchone()


def load_scan_image(path, scan_id):
    with closing(connect(path)) as db:
        row = db.execute("SELECT image_path, image FROM scans WHERE id = ?", (scan_id,)).fetchone()
    if row is None:
        return None, None
    return read_image_payload(path, row)


def delete_scan(path, scan_id):
    with closing(connect(path)) as db, db:
        row = db.execute("SELECT image_path FROM scans WHERE id = ?", (scan_id,)).fetchone()
        if row is None:
            return False
        db.execute("DELETE FROM scans WHERE id = ?", (scan_id,))
        db.execute("UPDATE drafts SET scan_id = NULL WHERE scan_id = ?", (scan_id,))
    file_path = resolve_image_path(path, row["image_path"])
    if file_path is not None:
        file_path.unlink(missing_ok=True)
    return True


def _fetch_for_export(path, scan_id=None):
    query = f"SELECT {SCAN_META_COLS} FROM scans"
    params = ()
    if scan_id is not None:
        query += " WHERE id = ?"
        params = (scan_id,)
    with closing(connect(path)) as db:
        return db.execute(query + " ORDER BY id", params).fetchall()


def export_csv(path, scan_id=None):
    records = _fetch_for_export(path, scan_id)
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow([
        "id", "created_at", "filename", "model", "threshold", "latency_ms", "notes", *CLASSES,
        "class", "confidence", "xmin", "ymin", "xmax", "ymax", "appearance", "appearance_prediction",
    ])
    for record in records:
        counts = json.loads(record["counts"])
        prefix = [
            record["id"], record["created_at"], record["filename"],
            record["model"], record["threshold"],
            record["latency_ms"] if record["latency_ms"] is not None else "",
            record["notes"] or "",
            *(counts[name] for name in CLASSES),
        ]
        detections = json.loads(record["detections"])
        if not detections:
            writer.writerow([*prefix, "", "", "", "", "", "", "", ""])
        for obj in detections:
            writer.writerow([*prefix, obj["class"], obj["confidence"], *obj["box"],
                             obj.get("appearance", ""), obj.get("appearance_prediction", "")])
    return output.getvalue().encode("utf-8-sig")


def export_json(path, scan_id=None):
    records = _fetch_for_export(path, scan_id)
    scenes = []
    for record in records:
        counts = json.loads(record["counts"])
        scenes.append({
            "id": record["id"],
            "created_at": record["created_at"],
            "filename": record["filename"],
            "model": record["model"],
            "threshold": record["threshold"],
            "latency_ms": record["latency_ms"],
            "notes": record["notes"],
            "image_path": record["image_path"],
            "counts": counts,
            "total_count": sum(counts.values()),
            "detections": json.loads(record["detections"]),
        })
    payload = {
        "exported_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "classes": list(CLASSES),
        "scene_count": len(scenes),
        "scenes": scenes,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
