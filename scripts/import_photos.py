"""Import the owner's photo folder (photos + photos_v2.csv) into data/ for training.

Usage: .venv/bin/python scripts/import_photos.py ~/Dropbox/PlateCheckAI

Copies photos unchanged into data/raw/egg_bites/, writes data/metadata/photos.csv
with sha256 hashes (weights like "n/a" stay blank), and copies the reviewed crops
from config/photo-crops.json into data/metadata/crops.json.
"""

import csv
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import ROOT, file_sha256, write_manifest  # noqa: E402


def import_folder(source: Path) -> int:
    """Copy photos and build the manifest; returns the number of photos imported."""
    raw = ROOT / "data/raw/egg_bites"
    raw.mkdir(parents=True, exist_ok=True)
    with open(source / "photos_v2.csv", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    manifest = []
    for row in rows:
        photo = source / row["filename"]
        if not photo.is_file():
            raise SystemExit(f"Missing photo listed in photos_v2.csv: {photo}")
        target = raw / row["filename"]
        if not target.exists():
            shutil.copy2(photo, target)
        weight = (row.get("measured_food_g") or "").strip()
        try:
            weight = f"{float(weight):g}"
        except ValueError:
            weight = ""  # missing stays missing
        manifest.append({"filename": row["filename"], "sha256": file_sha256(target),
                         "sample_id": row.get("sample_id", ""), "batch_id": row.get("batch_id", ""),
                         "appearance_label": row.get("appearance_label", ""),
                         "measured_food_g": weight, "split": row.get("split", ""),
                         "notes": row.get("notes", "")})
    write_manifest(manifest, ROOT / "data/metadata/photos.csv")
    crops = ROOT / "config/photo-crops.json"
    if crops.is_file():
        shutil.copy2(crops, ROOT / "data/metadata/crops.json")
    return len(manifest)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(f"Imported {import_folder(Path(sys.argv[1]).expanduser())} photos.")
