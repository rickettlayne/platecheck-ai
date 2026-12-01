"""Plain-language context for an appearance score.

The model only learns "acceptable" vs "needs review", so it cannot name a defect.
To give staff a likely cause, a new photo is compared with the owner's labeled
training photos (by the model's own 512 features) and the causes written in the
owner's notes for the most similar flagged photos are reported as a hint.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from PIL import Image

from src.dataset import ROOT, model_crop

REFERENCES_FILE = "references.json"
MISSING = "Cheese missing or too little on top"
UNMELTED = "Cheese not melted enough (under about 30%)"
GOOD = "Melted cheese on top"
# What the owner's standard (config/appearance-standards.json) asks for.
CHECKS = ["Cheese on top of the egg bite",
          "Cheese at least about 30% melted (partly melted is fine)"]


def cause_of(row: dict) -> str:
    """The defect behind a labeled photo, from its label and the owner's notes."""
    if row["appearance_label"] != "appearance_review":
        return GOOD
    notes = row.get("notes", "").lower()
    if any(word in notes for word in ("no cheese", "missing cheese", "not enough cheese")):
        return MISSING
    return UNMELTED


def band(score: float, threshold: float) -> str:
    """Score in plain words."""
    if score < threshold:
        return "Below the standard"
    if score < max(threshold + .25, .6):
        return "Borderline: meets the standard, but only just"
    return "Clearly meets the standard"


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) or 1)


def nearest(features: list[float], references: list[dict], k: int = 5) -> list[dict]:
    """The k most similar reference photos, most similar first."""
    ranked = sorted(references, key=lambda ref: _cosine(features, ref["features"]), reverse=True)
    return ranked[:k]


def likely_cause(features: list[float], references: list[dict], k: int = 5) -> str | None:
    """Most common defect among the k most similar flagged photos, or None."""
    flagged = [r for r in references if r["cause"] != GOOD]
    if not flagged:
        return None
    return Counter(r["cause"] for r in nearest(features, flagged, k)).most_common(1)[0][0]


def overlay(image: Image.Image, cam: list[list[float]], size: int = 336) -> Image.Image:
    """Tint the parts of the cropped photo that pushed the score toward review."""
    import numpy as np
    base = image.convert("RGB").resize((size, size))
    heat = Image.fromarray((np.asarray(cam, dtype=float) * 255).astype("uint8")).resize(
        (size, size), Image.BILINEAR)
    alpha = (np.asarray(heat, dtype=float) / 255 * .6)[..., None]
    red = np.zeros((size, size, 3)); red[...] = (229, 83, 75)
    mixed = np.asarray(base, dtype=float) * (1 - alpha) + red * alpha
    return Image.fromarray(mixed.astype("uint8"))


def load_references(model_dir: Path) -> list[dict]:
    """Reference features saved next to the model; empty if not built."""
    path = Path(model_dir) / REFERENCES_FILE
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return []
    return data.get("photos", [])


def build_references(model, rows: list[dict], photo_dir: Path, crops: dict | None = None) -> list[dict]:
    """Features, label and cause for each row's photo (cropped as in training)."""
    from src.train import open_photo
    crops = crops or {}
    return [{"filename": r["filename"], "label": r["appearance_label"], "cause": cause_of(r),
             "features": [round(v, 5) for v in model.features(
                 model_crop(open_photo(Path(photo_dir) / r["filename"]), crops.get(r.get("sha256"))))]}
            for r in rows]


def main(argv=None) -> None:
    """Build models/references.json from the train + val photos; report a hold-out check."""
    from src.model import MODEL_DIR, AppearanceModel
    from src.train import SPLIT_MANIFEST
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--photos", type=Path, default=ROOT / "data/raw/egg_bites")
    parser.add_argument("--manifest", type=Path, default=ROOT / "config/photos_v3.csv")
    args = parser.parse_args(argv)
    model = AppearanceModel(MODEL_DIR)
    with open(SPLIT_MANIFEST, newline="") as handle:
        splits = {r["filename"]: r["split"] for r in csv.DictReader(handle)}
    with open(args.manifest, newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["appearance_label"]]
    fit = [r for r in rows if splits.get(r["filename"]) in ("train", "val")]
    test = [r for r in rows if splits.get(r["filename"]) == "test"]
    references = build_references(model, fit, args.photos)
    (MODEL_DIR / REFERENCES_FILE).write_text(json.dumps(
        {"model_version": model.version, "photos": references}))
    # How often the hint names the owner's own cause for flagged photos it never saw:
    # leave-one-out on train + val, and the untouched test photos.
    loo = [(likely_cause(ref["features"], [o for o in references if o is not ref]), ref["cause"])
           for ref in references if ref["cause"] != GOOD]
    from src.train import open_photo
    tested = [(likely_cause(model.features(model_crop(open_photo(args.photos / r["filename"]))),
                            references), cause_of(r))
              for r in test if cause_of(r) != GOOD]
    print(json.dumps({
        "references": len(references),
        "leave_one_out_cause_match": f"{sum(a == b for a, b in loo)}/{len(loo)}",
        "test_cause_match": f"{sum(a == b for a, b in tested)}/{len(tested)}",
        "test_detail": [[r["filename"], a, b] for r, (a, b) in
                        zip([r for r in test if cause_of(r) != GOOD], tested)],
    }, indent=2))


if __name__ == "__main__":
    main()
