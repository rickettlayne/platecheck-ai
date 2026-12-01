"""Weight parsing, explicit skipping, OCR confirmation, and photo invalidation."""

import os
import tempfile

# Keep test checks out of the real results folder.
os.environ.setdefault("PLATECHECK_RESULTS_DIR", tempfile.mkdtemp(prefix="platecheck-results-"))
# Tests expect "Model not trained" unless they point at a model on purpose.
os.environ["PLATECHECK_MODEL_DIR"] = tempfile.mkdtemp(prefix="platecheck-no-model-")
import unittest
from unittest.mock import patch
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
            app = AppTest.from_file(str(APP)).run()
            app.radio(key="weight_mode").set_value("Skip weight").run()
            app.button(key="check").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            text = "\n".join(x.value for x in app.markdown)
            self.assertIn("SKIPPED", text)
            self.assertIn("NOT READY", text)

    def test_ocr_confirmation_and_new_photo_reset(self):
        with patch("streamlit.file_uploader", return_value=photo_file()) as upload, \
                patch("src.photo_weight.read_weight_candidates", return_value=[(7.3, "g")]):
            app = AppTest.from_file(str(APP)).run()
            app.button[0].click().run()
            self.assertIsNone(app.number_input[0].value)
            app.selectbox(key="ocr_unit").set_value("g").run()
            app.button[1].click().run()
            self.assertEqual(app.number_input[0].value, 7.3)
            self.assertFalse(app.exception)
            upload.return_value = None
            app.run()
            self.assertIsNone(app.number_input[0].value)
            self.assertFalse(app.exception)

    def test_missing_reading_offers_manual_or_skip(self):
        with patch("streamlit.file_uploader", return_value=photo_file()), \
                patch("src.photo_weight.read_weight_candidates", return_value=[]):
            app = AppTest.from_file(str(APP)).run()
            app.button[0].click().run()
            self.assertIn("No clear weight found", app.info[0].value)
