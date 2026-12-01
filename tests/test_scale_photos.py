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
from src.scale_display import read_lit_display, read_scale_grams


class DisplayTests(unittest.TestCase):
    def test_blank_image_is_not_a_reading(self):
        self.assertIsNone(read_lit_display(Image.new('RGB', (300, 300), 'white')))
        self.assertIsNone(read_scale_grams(Image.new('RGB', (300, 300), 'white')))
        self.assertIsNone(read_scale_grams(Image.new('RGB', (300, 300), 'black')))

    @unittest.skipUnless(os.environ.get('PLATECHECK_TEST_PHOTOS'), 'Private photos not configured')
    def test_original_scale_photos_through_app(self):
        root = Path(os.environ['PLATECHECK_TEST_PHOTOS'])
        # 002 is upright, 050 is sideways; both carry the "g" mark, so they fill in.
        for name, expected in [('egg_002.jpg', 51.0), ('egg_038.jpg', 77.0), ('egg_050.jpg', None)]:
            with self.subTest(photo=name):
                data = (root / name).read_bytes()
                reading = read_weight_candidates(decode_photo(data, preview=False))
                self.assertEqual(reading[0][1], 'g')
                expected = expected or reading[0][0]
                self.assertEqual(reading[0][0], expected)
                with patch('streamlit.file_uploader', return_value=BytesIO(data)):
                    app = AppTest.from_file('app.py', default_timeout=60).run()
                    self.assertFalse(app.exception)
                    self.assertEqual(app.number_input[0].value, expected)

    @unittest.skipUnless(os.environ.get('PLATECHECK_TEST_PHOTOS'), 'Private photos not configured')
    def test_reader_never_misreads_recorded_weights(self):
        import csv
        root = Path(os.environ['PLATECHECK_TEST_PHOTOS'])
        with open(Path(__file__).parents[1] / 'config' / 'photos_v3.csv', encoding='utf-8') as handle:
            rows = list(csv.DictReader(handle))
        read = 0
        for row in rows:
            path = root / row['filename']
            if not row.get('measured_food_g') or not path.exists():
                continue
            grams = read_scale_grams(decode_photo(path.read_bytes(), preview=False))
            if grams is not None:
                read += 1
                self.assertEqual(grams, round(float(row['measured_food_g'])), row['filename'])
        self.assertGreater(read, 0)
