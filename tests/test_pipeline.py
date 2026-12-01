"""Data splits, crops, decision rules, records, and an end-to-end training smoke test."""

import csv
import os
import tempfile
from pathlib import Path

os.environ.setdefault("PLATECHECK_RESULTS_DIR", tempfile.mkdtemp(prefix="platecheck-results-"))
# Tests expect "Model not trained" unless they point at a model on purpose.
os.environ["PLATECHECK_MODEL_DIR"] = tempfile.mkdtemp(prefix="platecheck-no-model-")
import unittest
from unittest.mock import patch

from PIL import Image

from src.dataset import (apply_crop, assign_splits, check_no_leakage, labeled_rows,
                         load_model_settings, square_crop, validate_crop)
from src.decision import NOT_READY, PASS, REVIEW, decide
from src.records import save_prediction

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def synthetic_rows(n=40):
    """Rows for invented images; two photos per batch, mixed labels."""
    return [{"filename": f"e{i}.jpg", "sha256": f"h{i}", "batch_id": f"b{i // 2}",
             "appearance_label": "acceptable" if i % 2 else "appearance_review", "split": ""}
            for i in range(n)]


class SplitTests(unittest.TestCase):
    def test_batches_never_cross_splits(self):
        fractions = load_model_settings()["split_fractions"]
        rows = assign_splits(synthetic_rows(), fractions, seed=42)
        check_no_leakage(rows)
        self.assertEqual({r["split"] for r in rows}, {"train", "val", "test"})
        self.assertEqual(rows, assign_splits(synthetic_rows(), fractions, seed=42))

    def test_existing_split_is_kept_for_whole_group(self):
        rows = synthetic_rows()
        rows[0]["split"] = rows[1]["split"] = "test"
        result = assign_splits(rows, {"train": .6, "val": .2, "test": .2}, seed=1)
        self.assertEqual(result[0]["split"], "test")
        self.assertEqual(result[1]["split"], "test")
        rows[1]["split"] = "train"
        with self.assertRaises(ValueError):
            assign_splits(rows, {"train": .6, "val": .2, "test": .2}, seed=1)

    def test_duplicate_image_joins_its_groups(self):
        rows = synthetic_rows()
        rows[0]["sha256"] = rows[39]["sha256"]  # same photo filed in batches b0 and b19
        result = assign_splits(rows, {"train": .6, "val": .2, "test": .2}, seed=3)
        check_no_leakage(result)
        self.assertEqual(result[0]["split"], result[38]["split"])

    def test_leak_detected(self):
        rows = [{"sha256": "x", "split": "train"}, {"sha256": "x", "split": "test"}]
        with self.assertRaisesRegex(ValueError, "both"):
            check_no_leakage(rows)

    def test_labels_are_validated_and_blank_labels_skipped(self):
        with tempfile.TemporaryDirectory() as folder:
            Image.new("RGB", (10, 10)).save(Path(folder) / "a.jpg")
            classes = ["acceptable", "appearance_review"]
            rows = labeled_rows([{"filename": "a.jpg", "appearance_label": ""}], classes, folder)
            self.assertEqual(rows, [])
            with self.assertRaisesRegex(ValueError, "not one of"):
                labeled_rows([{"filename": "a.jpg", "appearance_label": "ok"}], classes, folder)
            with self.assertRaisesRegex(ValueError, "missing"):
                labeled_rows([{"filename": "b.jpg", "appearance_label": "acceptable"}],
                             classes, folder)


class CropTests(unittest.TestCase):
    def test_square_crop_stays_inside(self):
        box = square_crop(1.0, 0.0, 0.5, 400, 200)
        validate_crop(box)
        self.assertEqual(apply_crop(Image.new("RGB", (400, 200)), box).size, (100, 100))

    def test_invalid_crop_rejected(self):
        for box in ({"left": -.1, "top": 0, "width": .5, "height": .5},
                    {"left": .6, "top": 0, "width": .5, "height": .5},
                    {"left": 0, "top": 0, "width": 0, "height": .5}, {"left": 0}):
            with self.assertRaises(ValueError):
                validate_crop(box)

    def test_no_crop_uses_center_square(self):
        self.assertEqual(apply_crop(Image.new("RGB", (300, 200)), None).size, (200, 200))


class DecisionTests(unittest.TestCase):
    def test_pass_requires_both_checks(self):
        self.assertEqual(decide("acceptable", .9, .6, "WITHIN RANGE", True).status, PASS)
        self.assertEqual(decide("acceptable", .6, .6, "WITHIN RANGE", True).status, PASS)

    def test_review_reasons(self):
        result = decide("appearance_review", .2, .6, "OVERWEIGHT", True)
        self.assertEqual(result.status, REVIEW)
        self.assertEqual(len(result.reasons), 2)
        self.assertEqual(decide("acceptable", .9, .6, "SKIPPED", True).status, REVIEW)
        self.assertEqual(decide("acceptable", .9, .6, "UNDERWEIGHT", True).status, REVIEW)

    def test_owner_pass_threshold(self):
        import json, tempfile
        from src.model import owner_pass_threshold
        self.assertEqual(owner_pass_threshold(), 0.30)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "standards.json"
            path.write_text(json.dumps({"pass_threshold": 2}))
            self.assertIsNone(owner_pass_threshold(path))
            self.assertIsNone(owner_pass_threshold(Path(folder) / "missing.json"))

    def test_missing_model_or_settings_is_not_ready(self):
        result = decide(None, None, None, "WITHIN RANGE", True)
        self.assertEqual((result.status, result.reasons), (NOT_READY, ["Model not trained"]))
        self.assertEqual(decide("acceptable", .9, .6, "WITHIN RANGE", False).status, NOT_READY)


class RecordTests(unittest.TestCase):
    def test_record_appended_and_camera_photo_saved(self):
        with tempfile.TemporaryDirectory() as folder:
            first = save_prediction({"decision": "PASS", "reasons": ["a", "b"],
                                     "crop": {"left": 0}}, Path(folder), b"\x89PNG....")
            save_prediction({"decision": "REVIEW"}, Path(folder))
            with open(Path(folder) / "predictions.csv") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([r["decision"] for r in rows], ["PASS", "REVIEW"])
            self.assertEqual(rows[0]["reasons"], "a | b")
            self.assertTrue((Path(folder) / "captures" / f"{first['run_id']}.png").is_file())
            self.assertEqual(len(list((Path(folder) / "captures").iterdir())), 1)


@unittest.skipUnless(HAVE_TORCH, "Training packages not installed")
class TrainingSmokeTests(unittest.TestCase):
    """Train briefly on invented colour swatches; checks plumbing, not accuracy."""

    @classmethod
    def setUpClass(cls):
        from src.evaluate import evaluate
        from src.train import train
        cls.folder = tempfile.TemporaryDirectory()
        root = Path(cls.folder.name)
        photos = root / "photos"
        photos.mkdir()
        rows = synthetic_rows()
        for row in rows:
            base = (230, 190, 90) if row["appearance_label"] == "acceptable" else (60, 40, 20)
            colour = tuple(c + int(row["filename"][1:-4]) % 7 for c in base)  # unique images
            Image.new("RGB", (64, 48), colour).save(photos / row["filename"])
        with open(root / "photos.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["filename", "batch_id", "appearance_label"])
            writer.writeheader()
            writer.writerows({k: r[k] for k in writer.fieldnames} for r in rows)
        settings = {**load_model_settings(), "epochs": 3}
        cls.root, cls.photos = root, photos
        cls.metadata = train(photos, root / "photos.csv", root / "none.json", root / "models",
                             root / "split.csv", settings, pretrained=False, log=lambda *_: None)
        cls.metrics = evaluate(photos, root / "split.csv", root / "none.json", root / "models",
                               root / "eval")

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_checkpoint_metadata(self):
        for key in ("threshold", "classes", "data_manifest_sha256", "environment", "split_counts"):
            self.assertIn(key, self.metadata)
        self.assertTrue(0 <= self.metadata["threshold"] <= 1)

    def test_evaluation_outputs(self):
        for name in ("metrics.json", "confusion_matrix.png", "test_predictions.csv"):
            self.assertTrue((self.root / "eval" / name).is_file())
        self.assertIn("majority_baseline", self.metrics)

    def test_crossval_pools_every_photo(self):
        from src.crossval import crossval
        settings = {**load_model_settings(), "epochs": 1}
        result = crossval(self.photos, self.root / "photos.csv", self.root / "none.json", folds=3,
                          out=self.root / "cv.json", settings=settings, pretrained=False)
        self.assertEqual(len(result["out_of_fold"]), 40)
        self.assertTrue((self.root / "cv.json").is_file())

    def test_app_uses_trained_model(self):
        from streamlit.testing.v1 import AppTest
        from test_app import APP, photo_file
        with patch.dict(os.environ, {"PLATECHECK_MODEL_DIR": str(self.root / "models")}), \
                patch("streamlit.file_uploader", return_value=photo_file()):
            app = AppTest.from_file(str(APP), default_timeout=60).run()
            app.checkbox(key="tared").check()
            app.number_input(key="weight").set_value(60.0)
            app.button(key="check").click().run()
            self.assertFalse(app.exception)
            rendered = "\n".join(item.value for item in app.markdown)
            self.assertRegex(rendered, "PASS|REVIEW")
            self.assertIn("pass ≥", rendered)
            self.assertTrue(any("standard" in c.value for c in app.caption))
            self.assertTrue(app.expander)
            self.assertNotIn("Model not trained", rendered)

    def test_review_map_and_references(self):
        from src.explain import build_references, likely_cause
        from src.model import AppearanceModel
        model = AppearanceModel(self.root / "models")
        image = Image.new("RGB", (120, 120), (214, 160, 60))
        cam = model.review_map(image)
        self.assertEqual((len(cam), len(cam[0])), (7, 7))
        self.assertTrue(all(0 <= v <= 1 for row in cam for v in row))
        with open(self.root / "photos.csv", newline="") as handle:
            rows = list(csv.DictReader(handle))[:6]
        refs = build_references(model, rows, self.photos)
        self.assertEqual(len(refs[0]["features"]), 512)
        likely_cause(refs[0]["features"], refs)


if __name__ == "__main__":
    unittest.main()
