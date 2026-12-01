"""Exercise the prototype's input handling and honest readiness state."""

import os
import tempfile

# Keep test checks out of the real results folder.
os.environ.setdefault("PLATECHECK_RESULTS_DIR", tempfile.mkdtemp(prefix="platecheck-results-"))
# Tests expect "Model not trained" unless they point at a model on purpose.
os.environ["PLATECHECK_MODEL_DIR"] = tempfile.mkdtemp(prefix="platecheck-no-model-")

from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest

from src.images import decode_photo

APP = Path(__file__).resolve().parents[1] / "app.py"


def photo_file() -> BytesIO:
    """Create an in-memory fixture, never a training or prediction image."""
    output = BytesIO()
    Image.new("RGB", (80, 60), "white").save(output, format="PNG")
    return output


class PrototypeTests(unittest.TestCase):
    def test_empty_submission_explains_missing_inputs(self):
        app = AppTest.from_file(str(APP), default_timeout=30).run()
        self.assertFalse(app.exception)
        app.button(key="check").click().run()
        self.assertFalse(app.exception)
        # Photo and weight are missing; the tare box starts checked.
        self.assertEqual(len(app.error), 2)
        self.assertTrue(app.checkbox(key="tared").value)

    def test_verdict_badges_are_distinct(self):
        from src.ui import verdict_badge
        self.assertIn("#3FB37F", verdict_badge("PASS"))
        self.assertIn("#E5534B", verdict_badge("REVIEW"))
        self.assertIn("NOT READY", verdict_badge("NOT READY"))

    def test_weight_results_and_invalidation(self):
        # AppTest has no uploader interaction API; provide the upload at its boundary.
        with patch("streamlit.file_uploader", return_value=photo_file()):
            app = AppTest.from_file(str(APP), default_timeout=30).run()
            app.checkbox[0].check()
            for weight, expected in ((54.0, "Underweight"), (60.0, "Within range"),
                                     (76.0, "Overweight")):
                app.number_input[0].set_value(weight)
                app.button(key="check").click().run()
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                rendered = "\n".join(item.value for item in app.markdown)
                self.assertIn(expected, rendered)
                self.assertIn("NOT READY", rendered)
                self.assertIn("Model not trained", rendered)
            app.number_input[0].set_value(60.0).run()
            self.assertNotIn("Overweight", "\n".join(x.value for x in app.markdown))
            app.checkbox[0].uncheck()
            app.button(key="check").click().run()
            self.assertIn("zeroed", app.error[0].value)

    def test_invalid_photo(self):
        with patch("streamlit.file_uploader", return_value=BytesIO(b"not a photo")):
            app = AppTest.from_file(str(APP), default_timeout=30).run()
            self.assertFalse(app.exception)
            self.assertIn("could not be opened", app.error[0].value)

    def test_photo_decoder(self):
        self.assertEqual(decode_photo(photo_file().getvalue()).size, (80, 60))
        with self.assertRaises(ValueError):
            decode_photo(b"invalid")

    def test_original_resolution_preserved_for_text_recognition(self):
        output = BytesIO()
        Image.new("RGB", (2400, 1800)).save(output, format="PNG")
        self.assertEqual(decode_photo(output.getvalue()).size, (1600, 1200))
        self.assertEqual(decode_photo(output.getvalue(), preview=False).size, (2400, 1800))

    def test_multi_picture_jpeg_uses_primary_photo(self):
        output = BytesIO()
        primary = Image.new("RGB", (80, 60), "red")
        secondary = Image.new("RGB", (40, 30), "blue")
        primary.save(output, format="MPO", save_all=True, append_images=[secondary])
        with Image.open(BytesIO(output.getvalue())) as source:
            self.assertEqual(source.format, "MPO")
        decoded = decode_photo(output.getvalue())
        self.assertEqual(decoded.size, (80, 60))
        self.assertGreater(decoded.getpixel((0, 0))[0], 240)
        with patch("streamlit.file_uploader", return_value=output):
            app = AppTest.from_file(str(APP), default_timeout=30).run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)

    def test_unsupported_format_has_conversion_guidance(self):
        output = BytesIO()
        Image.new("RGB", (10, 10)).save(output, format="GIF")
        with self.assertRaisesRegex(ValueError, "GIF.*Export it as JPEG or PNG"):
            decode_photo(output.getvalue())


if __name__ == "__main__":
    unittest.main()
