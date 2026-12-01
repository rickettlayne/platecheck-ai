"""Automatic egg-bite crop: synthetic checks, plus the owner's photos when available."""

import json
import os
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from src.autocrop import find_egg_bite
from src.images import decode_photo

ROOT = Path(__file__).resolve().parents[1]


def overlap(a: dict, b: dict) -> float:
    """Intersection over union of two normalized boxes."""
    width = min(a["left"] + a["width"], b["left"] + b["width"]) - max(a["left"], b["left"])
    height = min(a["top"] + a["height"], b["top"] + b["height"]) - max(a["top"], b["top"])
    inter = max(0, width) * max(0, height)
    return inter / (a["width"] * a["height"] + b["width"] * b["height"] - inter)


class AutoCropTests(unittest.TestCase):
    def test_finds_warm_blob_off_centre(self):
        image = Image.new("RGB", (800, 600), (235, 232, 226))
        ImageDraw.Draw(image).ellipse((500, 80, 620, 200), fill=(214, 160, 60))
        box = find_egg_bite(image)
        self.assertIsNotNone(box)
        centre_x = (box["left"] + box["width"] / 2) * 800
        centre_y = (box["top"] + box["height"] / 2) * 600
        self.assertAlmostEqual(centre_x, 560, delta=15)
        self.assertAlmostEqual(centre_y, 140, delta=15)
        self.assertLess(box["width"] * 800, 260)

    def test_plain_photo_has_no_egg_bite(self):
        self.assertIsNone(find_egg_bite(Image.new("RGB", (400, 300), "white")))

    @unittest.skipUnless(os.environ.get("PLATECHECK_TEST_PHOTOS"), "Private photos not configured")
    def test_matches_reviewed_crops_on_every_photo(self):
        root = Path(os.environ["PLATECHECK_TEST_PHOTOS"])
        reviewed = json.loads((ROOT / "config/photo-crops.json").read_text())
        for box in reviewed.values():
            with self.subTest(photo=box["filename"]):
                photo = decode_photo((root / box["filename"]).read_bytes(), preview=False)
                found = find_egg_bite(photo)
                self.assertIsNotNone(found)
                self.assertGreater(overlap(found, box), 0.6)


if __name__ == "__main__":
    unittest.main()
