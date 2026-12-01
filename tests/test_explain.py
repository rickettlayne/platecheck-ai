"""Plain-language appearance context: bands, causes, similar photos and overlay."""

import unittest

from PIL import Image

from src.explain import GOOD, MISSING, UNMELTED, band, cause_of, likely_cause, nearest, overlay


class ExplainTests(unittest.TestCase):
    def test_cause_from_owner_notes(self):
        self.assertEqual(cause_of({"appearance_label": "acceptable", "notes": ""}), GOOD)
        self.assertEqual(cause_of({"appearance_label": "appearance_review",
                                   "notes": "no cheese on top; under weight"}), MISSING)
        self.assertEqual(cause_of({"appearance_label": "appearance_review",
                                   "notes": "relabeled under 30% melt rule"}), UNMELTED)

    def test_bands(self):
        self.assertEqual(band(.15, .30), "Below the standard")
        self.assertTrue(band(.37, .30).startswith("Borderline"))
        self.assertEqual(band(.9, .30), "Clearly meets the standard")

    def test_likely_cause_uses_most_similar_flagged_photos(self):
        refs = [{"features": [1, 0], "cause": MISSING}, {"features": [.9, .1], "cause": MISSING},
                {"features": [0, 1], "cause": UNMELTED}, {"features": [1, 0], "cause": GOOD}]
        self.assertEqual(likely_cause([1, .05], refs, k=2), MISSING)
        self.assertEqual(likely_cause([0, 1], refs, k=1), UNMELTED)
        self.assertIsNone(likely_cause([1, 0], [refs[3]]))
        self.assertEqual(nearest([0, 1], refs, k=1)[0]["cause"], UNMELTED)

    def test_overlay_keeps_size(self):
        cam = [[0.0] * 7 for _ in range(7)]
        cam[3][3] = 1.0
        image = overlay(Image.new("RGB", (100, 100), "white"), cam, size=140)
        self.assertEqual(image.size, (140, 140))
        self.assertNotEqual(image.getpixel((70, 70)), (255, 255, 255))
        self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))


if __name__ == "__main__":
    unittest.main()
