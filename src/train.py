"""Train the appearance head on labeled photos and freeze a validation threshold.

Usage (from the project folder):
    .venv/bin/python -m src.train --photos data/raw/egg_bites \
        --manifest data/metadata/photos.csv

The test split is never used here. Run `python -m src.evaluate` afterwards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.dataset import (ROOT, apply_crop, assign_splits, check_no_leakage, labeled_rows,
                         load_crops, load_model_settings, read_manifest, write_manifest)
from src.model import MODEL_DIR, build_model, eval_transform, save_checkpoint, train_transform

SPLIT_MANIFEST = ROOT / "data/metadata/photos_split.csv"


def open_photo(path: Path) -> Image.Image:
    """Open a training photo upright in RGB, matching the app's decoding."""
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


class PhotoDataset(Dataset):
    """Cropped photos and class indices; crops are cached once, transforms run per item."""

    def __init__(self, rows, photo_dir, crops, classes, transform):
        self.images = [apply_crop(open_photo(Path(photo_dir) / r["filename"]), crops.get(r["sha256"]))
                       for r in rows]
        self.targets = [classes.index(r["appearance_label"]) for r in rows]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index):
        return self.transform(self.images[index]), self.targets[index]


def set_seed(seed: int) -> None:
    """Make shuffling, augmentation, and head initialization repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def choose_threshold(scores: list[float], is_acceptable: list[bool]) -> float | None:
    """Pick the acceptable-score cut-off with the best balanced accuracy on validation.

    Ties go to the higher (stricter) threshold, so fewer defects are passed.
    Returns None when validation lacks either class.
    """
    if all(is_acceptable) or not any(is_acceptable):
        return None
    best, best_value = None, -1.0
    for threshold in sorted(set(scores) | {0.5}):
        predicted = [s >= threshold for s in scores]
        tpr = sum(p and a for p, a in zip(predicted, is_acceptable)) / sum(is_acceptable)
        tnr = (sum((not p) and (not a) for p, a in zip(predicted, is_acceptable))
               / sum(not a for a in is_acceptable))
        value = (tpr + tnr) / 2
        if value >= best_value:
            best, best_value = threshold, value
    return float(best)


def manifest_hash(rows: list[dict]) -> str:
    """Fingerprint the exact images, labels and splits used for training."""
    text = "\n".join(f"{r['sha256']},{r['appearance_label']},{r['split']}"
                     for r in sorted(rows, key=lambda r: r["sha256"]))
    return hashlib.sha256(text.encode()).hexdigest()


def train(photo_dir: Path, manifest: Path, crops_path: Path, out_dir: Path = MODEL_DIR,
          split_manifest: Path = SPLIT_MANIFEST, settings: dict | None = None,
          pretrained: bool = True, log=print) -> dict:
    """Split, train the head, choose the threshold on validation, and save everything."""
    settings = settings or load_model_settings()
    classes, seed = settings["classes"], settings["seed"]
    set_seed(seed)
    rows = labeled_rows(read_manifest(manifest), classes, photo_dir)
    if not rows:
        raise ValueError("No labeled photos found. Fill appearance_label in the manifest.")
    rows = assign_splits(rows, settings["split_fractions"], seed)
    check_no_leakage(rows)
    write_manifest(rows, split_manifest)
    crops = load_crops(crops_path)
    by_split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    counts = {s: {c: sum(r["appearance_label"] == c for r in rs) for c in classes}
              for s, rs in by_split.items()}
    log(f"Images per split and class: {json.dumps(counts)}")
    if not by_split["train"] or len({r["appearance_label"] for r in by_split["train"]}) < 2:
        raise ValueError("The training split needs examples of both classes.")

    model = build_model(len(classes), pretrained=pretrained)
    model.eval()  # Frozen backbone: keep BatchNorm statistics fixed; only fc learns.
    train_data = PhotoDataset(by_split["train"], photo_dir, crops, classes, train_transform(settings))
    loader = DataLoader(train_data, batch_size=settings["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    frequency = torch.bincount(torch.tensor(train_data.targets), minlength=len(classes)).float()
    loss_fn = nn.CrossEntropyLoss(weight=frequency.sum() / (len(classes) * frequency.clamp(min=1)))
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=settings["learning_rate"])
    for epoch in range(settings["epochs"]):
        total = 0.0
        for inputs, targets in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(inputs), targets)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(targets)
        log(f"epoch {epoch + 1}/{settings['epochs']}  loss {total / len(train_data):.4f}")

    positive = classes.index(settings["positive_class"])
    threshold, source = None, "validation balanced accuracy"
    if by_split["val"]:
        val_data = PhotoDataset(by_split["val"], photo_dir, crops, classes, eval_transform(settings))
        with torch.no_grad():
            batch = torch.stack([val_data[i][0] for i in range(len(val_data))])
            scores = torch.softmax(model(batch), dim=1)[:, positive].tolist()
        threshold = choose_threshold(scores, [t == positive for t in val_data.targets])
    if threshold is None:
        threshold = settings.get("default_threshold") or 0.5
        source = "default (validation split lacked both classes; collect more data)"
        log(f"WARNING: threshold {threshold} not tuned: {source}")

    digest = manifest_hash(rows)
    stamp = datetime.now(timezone.utc)
    metadata = {
        "model_version": f"resnet18-head-{stamp:%Y%m%d-%H%M%S}-{digest[:8]}",
        "created": stamp.isoformat(timespec="seconds"),
        "architecture": "resnet18, frozen features, linear 2-class head",
        "pretrained_weights": "IMAGENET1K_V1" if pretrained else None,
        "classes": classes, "positive_class": settings["positive_class"],
        "threshold": threshold, "threshold_source": source,
        "preprocessing": {k: settings[k] for k in ("image_size", "normalize_mean", "normalize_std")},
        "training": {k: settings[k] for k in ("learning_rate", "batch_size", "epochs", "seed",
                                              "augment_rotation_degrees", "augment_brightness")},
        "split_counts": counts, "data_manifest_sha256": digest,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "torchvision": torchvision.__version__, "platform": platform.platform()},
    }
    save_checkpoint(model, metadata, out_dir)
    log(f"Saved {metadata['model_version']} with threshold {threshold:.3f} to {out_dir}")
    return metadata


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--photos", type=Path, default=ROOT / "data/raw/egg_bites")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/metadata/photos.csv")
    parser.add_argument("--crops", type=Path, default=ROOT / "data/metadata/crops.json")
    parser.add_argument("--out", type=Path, default=MODEL_DIR)
    args = parser.parse_args(argv)
    try:
        train(args.photos, args.manifest, args.crops, args.out)
    except (OSError, ValueError) as exc:
        sys.exit(f"Training stopped: {exc}")


if __name__ == "__main__":
    main()
