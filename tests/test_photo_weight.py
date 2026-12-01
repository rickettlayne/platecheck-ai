"""Weight parsing, explicit skipping, OCR confirmation, and photo invalidation."""

import os
import tempfile

# Keep test checks out of the real results folder.
os.environ.setdefault("PLATECHECK_RESULTS_DIR", tempfile.mkdtemp(prefix="platecheck-results-"))
# Tests expect "Model not trained" unless they point at a model on purpose.
os.environ["PLATECHECK_MODEL_DIR"] = tempfile.mkdtemp(prefix="platecheck-no-model-")
import unittest
from io import BytesIO
from unittest.mock import patch
from PIL import Image
from streamlit.testing.v1 import AppTest
from test_app import APP, photo_file
from src.photo_weight import weight_candidates, to_grams


class PhotoWeightTests(unittest.TestCase):
    def test_parser_does_not_extract_random_embedded_numbers(self):
        self.assertEqual(weight_candidates(["7.3 g", "7.3 g", "6.2", "Weight: 2 oz",
                                           "Capacity 5000g", "2026-11-24", "0", "-5 g"]),
                         [(7.3, "g"), (6.2, None), (2.0, "oz")])
        self.assertAlmostEqual(to_grams(2, "oz"), 56.699, places=3)

    def test_skip_needs_no_weight_or_tare(self):
        with patch("streamlit.file_uploader", return_value=photo_file()):
            app = AppTest.from_file(str(APP), default_timeout=30).run()
            app.radio(key="weight_mode").set_value("Skip weight").run()
            app.button(key="check").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            text = "\n".join(x.value for x in app.markdown)
            self.assertIn("Weight:** Skipped", text)
            self.assertIn("NOT READY", text)

    def test_scale_reading_fills_weight_automatically(self):
        with patch("streamlit.file_uploader", return_value=photo_file()), \
                patch("src.photo_weight.read_weight_candidates", return_value=[(62.0, "g")]):
            app = AppTest.from_file(str(APP), default_timeout=30).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.number_input[0].value, 62.0)
            self.assertIn("Read 62 g from the scale", app.info[0].value)
            app.checkbox(key="tared").check()
            app.button(key="check").click().run()
            text = "\n".join(x.value for x in app.markdown)
            self.assertIn("Within range · 62 g", text)
            # Typing over the reading is always allowed.
            app.number_input[0].set_value(80.0).run()
            app.button(key="check").click().run()
            text = "\n".join(x.value for x in app.markdown)
            self.assertIn("Overweight · 80 g", text)

    def test_reading_without_unit_is_grams_and_new_photo_resets(self):
        with patch("streamlit.file_uploader", return_value=photo_file()) as upload, \
                patch("src.photo_weight.read_weight_candidates", return_value=[(73.0, None)]) as read:
            app = AppTest.from_file(str(APP), default_timeout=30).run()
            self.assertEqual(app.number_input[0].value, 73.0)
            self.assertIn("Read 73 g", app.info[0].value)
            # A different photo the scale can't be read in must not keep the old weight.
            second = BytesIO()
            Image.new("RGB", (80, 60), "gray").save(second, format="PNG")
            upload.return_value = second
            read.return_value = []
            app.run()
            self.assertIsNone(app.number_input[0].value)
            self.assertIn("Couldn't read the scale", app.info[0].value)
            upload.return_value = None
            app.run()
            self.assertIsNone(app.number_input[0].value)
            self.assertFalse(app.exception)

    def test_missing_reading_offers_manual_or_skip(self):
        with patch("streamlit.file_uploader", return_value=photo_file()), \
                patch("src.photo_weight.read_weight_candidates", return_value=[]):
            app = AppTest.from_file(str(APP), default_timeout=30).run()
            self.assertIn("Couldn't read the scale", app.info[0].value)
            self.assertIsNone(app.number_input[0].value)
            app.number_input[0].set_value(60.0).run()
            self.assertEqual(app.number_input[0].value, 60.0)
