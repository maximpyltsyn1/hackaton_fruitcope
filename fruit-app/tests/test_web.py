from io import BytesIO
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

try:
    import flask
    import web
except ModuleNotFoundError:
    flask = None
    web = None


def make_png_bytes():
    buf = BytesIO()
    Image.new("RGB", (120, 120), (200, 80, 60)).save(buf, format="PNG")
    return buf.getvalue()


@unittest.skipIf(flask is None, "Flask is not installed in this Python environment")
class WebAppTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.orig_db = web.DATABASE
        web.DATABASE = Path(self.tmp.name) / "data" / "scans.sqlite3"
        web.setup_database()
        web.app.config["TESTING"] = True
        self.client = web.app.test_client()

    def tearDown(self):
        web.DATABASE = self.orig_db
        self.tmp.cleanup()

    def test_home_and_empty_history(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        resp = self.client.get("/history")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("История проверок", resp.get_data(as_text=True))

    def test_analyze_missing_file_returns_400(self):
        resp = self.client.post("/analyze", data={})
        self.assertEqual(resp.status_code, 400)

    def test_full_upload_save_history_export_delete_flow(self):
        png = make_png_bytes()
        fake_dets = [
            {"class": "apple", "confidence": 0.92, "box": [10.0, 10.0, 80.0, 80.0], "appearance_prediction": "no_visible_defects"}
        ]
        fake_counts = {"apple": 1, "banana": 0, "orange": 0, "pear": 0}

        with patch.object(web, "model_for", return_value=object()), patch.object(
            web, "analyze", return_value=(png, fake_counts, fake_dets, 15.0, (120, 120))
        ):
            resp = self.client.post(
                "/analyze",
                data={"photo": (BytesIO(png), "sample.png")},
                content_type="multipart/form-data",
            )
        self.assertEqual(resp.status_code, 303)
        preview_url = resp.headers["Location"]
        token = preview_url.rstrip("/").split("/")[-1]

        self.assertEqual(self.client.get(preview_url).status_code, 200)
        self.assertEqual(self.client.get(f"/preview/{token}/image").status_code, 200)

        save_resp = self.client.post(
            f"/preview/{token}/save",
            data={"notes": "integration check", "appearance_1": "no_visible_defects"},
        )
        self.assertEqual(save_resp.status_code, 303)
        saved_url = save_resp.headers["Location"]
        scan_id = int(saved_url.rstrip("/").split("/")[-1])

        saved_page = self.client.get(saved_url)
        self.assertEqual(saved_page.status_code, 200)
        self.assertIn("integration check", saved_page.get_data(as_text=True))

        csv_resp = self.client.get(f"/history/{scan_id}/export.csv")
        self.assertEqual(csv_resp.status_code, 200)
        self.assertIn("sample.png", csv_resp.get_data(as_text=True))

        json_resp = self.client.get("/history/export.json")
        self.assertEqual(json_resp.status_code, 200)
        exported = json.loads(json_resp.get_data(as_text=True))
        self.assertEqual(exported["scene_count"], 1)

        del_resp = self.client.post(f"/history/{scan_id}/delete")
        self.assertEqual(del_resp.status_code, 303)
        self.assertEqual(self.client.get(saved_url).status_code, 404)


if __name__ == "__main__":
    unittest.main()
