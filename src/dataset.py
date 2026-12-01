"""Photo manifest, crops, and batch-grouped data splits (no PyTorch required)."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODEL_SETTINGS = ROOT / "config/model-settings.json"
MANIFEST_FIELDS = ["filename", "sha256", "sample_id", "batch_id", "appearance_label",
                   "measured_food_g", "split", "notes"]
SPLITS = ("train", "val", "test")


def load_model_settings(path: Path = MODEL_SETTINGS) -> dict:
    """Load preprocessing and training settings and check the class list."""
    settings = json.loads(Path(path).read_text())
    classes = settings.get("classes")
    if not isinstance(classes, list) or len(classes) != 2 or len(set(classes)) != 2:
        raise ValueError("model-settings.json needs exactly two distinct classes.")
    if settings.get("positive_class") not in classes:
        raise ValueError("positive_class must be one of the classes.")
    fractions = settings.get("split_fractions", {})
    if set(fractions) != set(SPLITS) or not math.isclose(sum(fractions.values()), 1.0):
        raise ValueError("split_fractions needs train/val/test values summing to 1.")
    return settings


def file_sha256(path: Path) -> str:
    """Hash a file's bytes so records follow the image, not its filename."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path: Path) -> list[dict]:
    """Read photos.csv, keeping every column (extra metadata is preserved)."""
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "filename" not in reader.fieldnames:
            raise ValueError(f"{path} needs a 'filename' column.")
        return [{key: (value or "").strip() for key, value in row.items() if key}
                for row in reader]


def write_manifest(rows: list[dict], path: Path) -> None:
    """Write rows with the standard columns first and any extra columns after."""
    extra = [key for row in rows for key in row if key not in MANIFEST_FIELDS]
    fields = MANIFEST_FIELDS + list(dict.fromkeys(extra))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def labeled_rows(rows: list[dict], classes: list[str], photo_dir: Path) -> list[dict]:
    """Return rows with a known label and an existing photo; never invent labels.

    Raises ValueError for unknown label text so typos are fixed, not dropped.
    Fills a missing sha256 and rejects a hash that does not match the file.
    """
    usable = []
    for row in rows:
        label = row.get("appearance_label", "")
        if not label:
            continue
        if label not in classes:
            raise ValueError(f"{row['filename']}: label '{label}' is not one of {classes}.")
        path = Path(photo_dir) / row["filename"]
        if not path.is_file():
            raise ValueError(f"Photo listed in the manifest is missing: {path}")
        digest = file_sha256(path)
        if row.get("sha256") and row["sha256"] != digest:
            raise ValueError(f"{row['filename']}: sha256 does not match the file.")
        usable.append({**row, "sha256": digest})
    return usable


def group_keys(rows: list[dict]) -> list[str]:
    """Group rows that share a batch, a physical sample, or identical image bytes.

    Linked rows (e.g. the same photo filed under two batches) join one group, so
    nothing that could leak between training and testing is ever separated.
    """
    parent = list(range(len(rows)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for field in ("batch_id", "sample_id", "sha256"):
        first: dict[str, int] = {}
        for index, row in enumerate(rows):
            value = row.get(field)
            if value:
                parent[find(index)] = find(first.setdefault(value, index))
    return [f"group:{find(i)}" for i in range(len(rows))]


def assign_splits(rows: list[dict], fractions: dict, seed: int) -> list[dict]:
    """Assign train/val/test by group, roughly stratified by each group's majority label.

    Existing split values are kept as long as a whole group agrees. Groups never
    span two splits, so the same physical egg bite cannot be in train and test.
    """
    keys = group_keys(rows)
    groups: dict[str, list[dict]] = defaultdict(list)
    for key, row in zip(keys, rows):
        groups[key].append(row)
    fixed, free = {}, []
    for key, members in groups.items():
        given = {row.get("split", "") for row in members} - {""}
        if len(given) > 1:
            raise ValueError(f"Group {key} has rows in different splits: {sorted(given)}.")
        if given:
            split = given.pop()
            if split not in SPLITS:
                raise ValueError(f"Unknown split '{split}' in group {key}.")
            fixed[key] = split
        else:
            free.append(key)

    by_label: dict[str, list[str]] = defaultdict(list)
    for key in sorted(free):
        labels = [row["appearance_label"] for row in groups[key]]
        by_label[max(sorted(set(labels)), key=labels.count)].append(key)
    rng = random.Random(seed)
    assigned = dict(fixed)
    for label in sorted(by_label):
        label_keys = by_label[label]
        rng.shuffle(label_keys)
        # Fill the split that is furthest below its share of this label's images.
        counts = {split: 0 for split in SPLITS}
        total = sum(len(groups[key]) for key in label_keys)
        # Stable sort keeps the seeded shuffle among equal-sized groups.
        for key in sorted(label_keys, key=lambda k: -len(groups[k])):
            split = max(SPLITS, key=lambda s: fractions[s] * total - counts[s])
            assigned[key] = split
            counts[split] += len(groups[key])
    return [{**row, "split": assigned[key]} for key, row in zip(keys, rows)]


def check_no_leakage(rows: list[dict]) -> None:
    """Raise if a batch, sample, or identical image appears in more than one split."""
    for field in ("batch_id", "sample_id", "sha256"):
        seen: dict[str, str] = {}
        for row in rows:
            value = row.get(field)
            if not value:
                continue
            if seen.setdefault(value, row["split"]) != row["split"]:
                raise ValueError(f"{field} {value} appears in both {seen[value]} and {row['split']}.")


def load_crops(path: Path | None) -> dict:
    """Load crops.json (image sha256 -> normalized box); no file means automatic crops."""
    if path is None:
        return {}
    path = Path(path)
    if not path.is_file():
        return {}
    crops = json.loads(path.read_text())
    for digest, box in crops.items():
        validate_crop(box, digest)
    return crops


def validate_crop(box: dict, name: str = "crop") -> dict:
    """Check that a normalized crop lies inside the image and has positive size."""
    try:
        left, top, width, height = (float(box[k]) for k in ("left", "top", "width", "height"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{name}: crop needs numeric left, top, width, height.") from exc
    values = (left, top, width, height)
    if not all(math.isfinite(v) for v in values) or width <= 0 or height <= 0:
        raise ValueError(f"{name}: crop size must be positive.")
    if left < 0 or top < 0 or left + width > 1 + 1e-9 or top + height > 1 + 1e-9:
        raise ValueError(f"{name}: crop must lie within the image (0 to 1).")
    return {"left": left, "top": top, "width": width, "height": height}


def apply_crop(image: Image.Image, box: dict | None) -> Image.Image:
    """Crop with a normalized box; with no box, take the centered square."""
    w, h = image.size
    if box is None:
        side = min(w, h)
        left, top = (w - side) // 2, (h - side) // 2
        return image.crop((left, top, left + side, top + side))
    box = validate_crop(box)
    return image.crop((round(box["left"] * w), round(box["top"] * h),
                       round((box["left"] + box["width"]) * w),
                       round((box["top"] + box["height"]) * h)))


def model_crop(image: Image.Image, box: dict | None = None) -> Image.Image:
    """The image the model sees: a given box, else the automatically found egg bite.

    Training, evaluation and the app all go through here, so they crop the same way.
    """
    if box is None:
        from src.autocrop import find_egg_bite
        box = find_egg_bite(image)
    return apply_crop(image, box)


def square_crop(center_x: float, center_y: float, size: float, width: int, height: int) -> dict:
    """Build a normalized square crop (size is a fraction of the short side), clamped inside."""
    side = max(1.0, min(width, height) * size)
    left = min(max(center_x * width - side / 2, 0), width - side)
    top = min(max(center_y * height - side / 2, 0), height - side)
    return {"left": left / width, "top": top / height,
            "width": side / width, "height": side / height}
