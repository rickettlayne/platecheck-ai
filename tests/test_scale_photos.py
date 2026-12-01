"""Opt-in regression tests using the owner's private original photos."""

import os
import tempfile

# Keep test checks out of the real results folder.
os.environ.setdefault("PLATECHECK_RESULTS_DIR", tempfile.mkdtemp(prefix="platecheck-results-"))
# Tests expect "Model not trained" unless they point at a model on purpose.
os.environ["PLATECHECK_MODEL_DIR"] = tempfile.mkdtemp(prefix="platecheck-no-model-")
from io import BytesIO
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest
from src.images import decode_photo
from src.photo_weight import read_weight_candidates
from src.scale_display import read_lit_display


class DisplayTests(unittest.TestCase):
    def test_blank_image_is_not_a_reading(self):
        self.assertIsNone(read_lit_display(Image.new('RGB', (300, 300), 'white')))

    @unittest.skipUnless(os.environ.get('PLATECHECK_TEST_PHOTOS'), 'Private photos not configured')
    def test_original_scale_photos_through_app(self):
        root = Path(os.environ['PLATECHECK_TEST_PHOTOS'])
        for name, expected in [('egg_002.jpg', 51.0), ('egg_007.jpg', 73.0)]:
            with self.subTest(photo=name):
                data = (root / name).read_bytes()
                self.assertEqual(read_weight_candidates(decode_photo(data, preview=False)),
                                 [(expected, None)])
                with patch('streamlit.file_uploader', return_value=BytesIO(data)):
                    app = AppTest.from_file('app.py').run()
                    app.button[0].click().run()
                    self.assertFalse(app.exception)
                    self.assertEqual(app.session_state['candidates'], [(expected, None)])
                    self.assertIsNone(app.number_input[0].value)
                    app.selectbox(key='ocr_unit').set_value('g').run()
                    app.button[1].click().run()
                    self.assertEqual(app.number_input[0].value, expected)
                    self.assertFalse(app.exception)
                    app.checkbox(key='tared').check()
                    app.button(key='check').click().run()
                    text = '\n'.join(x.value for x in app.markdown)
                    self.assertIn('UNDERWEIGHT' if expected == 51 else 'OVERWEIGHT', text)
                    self.assertFalse(app.warning)
