"""Supplementary grouped cross-validation for very small datasets.

Usage: .venv/bin/python -m src.crossval --photos data/raw/egg_bites

With only a handful of appearance_review photos, a single test split holds one
or two defects, so its accuracy is unstable. This trains a fresh head per fold
(same settings, no sample in two folds) and pools every photo's out-of-fold
score. It does not change the saved model or replace the held-out test result.
Writes results/evaluation/crossval.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import (ROOT, group_keys, labeled_rows, load_crops, load_model_settings,
                         read_manifest)
from src.model import build_model, eval_transform, train_transform
from src.train import PhotoDataset, set_seed


def fit_head(rows, photo_dir, crops, settings, pretrained) -> nn.Module:
    """Train one frozen-backbone head exactly as src.train does."""
    classes = settings["classes"]
    model = build_model(len(classes), pretrained=pretrained)
    model.eval()
    data = PhotoDataset(rows, photo_dir, crops, classes, train_transform(settings))
    loader = DataLoader(data, batch_size=settings["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(settings["seed"]))
    counts = torch.bincount(torch.tensor(data.targets), minlength=len(classes)).float()
    loss_fn = nn.CrossEntropyLoss(weight=counts.sum() / (len(classes) * counts.clamp(min=1)))
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=settings["learning_rate"])
    for _ in range(settings["epochs"]):
        for inputs, targets in loader:
            optimizer.zero_grad()
            loss_fn(model(inputs), targets).backward()
            optimizer.step()
    return model


def crossval(photo_dir: Path, manifest: Path, crops_path: Path, folds: int = 5,
             out: Path = ROOT / "results/evaluation/crossval.json", settings: dict | None = None,
             pretrained: bool = True) -> dict:
    """Pooled out-of-fold scores, recall per class at 0.5, and ROC AUC."""
    from sklearn.metrics import confusion_matrix, roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    settings = settings or load_model_settings()
    set_seed(settings["seed"])
    classes, positive = settings["classes"], settings["positive_class"]
    rows = labeled_rows(read_manifest(manifest), classes, photo_dir)
    crops = load_crops(crops_path)
    labels = [r["appearance_label"] for r in rows]
    folds = min(folds, min(labels.count(c) for c in classes))
    if folds < 2:
        raise ValueError("Each class needs at least two photos for cross-validation.")
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=settings["seed"])
    scores = [0.0] * len(rows)
    for train_idx, test_idx in splitter.split(rows, labels, group_keys(rows)):
        model = fit_head([rows[i] for i in train_idx], photo_dir, crops, settings, pretrained)
        held = PhotoDataset([rows[i] for i in test_idx], photo_dir, crops, classes,
                            eval_transform(settings))
        with torch.no_grad():
            batch = torch.stack([held[i][0] for i in range(len(held))])
            fold_scores = torch.softmax(model(batch), 1)[:, classes.index(positive)].tolist()
        for i, score in zip(test_idx, fold_scores):
            scores[i] = score
    truth = [label == positive for label in labels]
    predicted = [positive if s >= 0.5 else classes[1 - classes.index(positive)] for s in scores]
    matrix = confusion_matrix(labels, predicted, labels=classes).tolist()
    result = {
        "folds": folds, "photos": len(rows), "class_counts": {c: labels.count(c) for c in classes},
        "roc_auc_acceptable": roc_auc_score(truth, scores),
        "at_threshold_0_5": {
            "confusion_matrix": {"labels": classes, "rows_true_cols_predicted": matrix},
            "recall": {c: matrix[i][i] / max(1, sum(matrix[i])) for i, c in enumerate(classes)},
        },
        "out_of_fold": [{"filename": r["filename"], "label": r["appearance_label"],
                         "acceptable_score": round(s, 4)} for r, s in zip(rows, scores)],
        "pretrained_weights": "IMAGENET1K_V1" if pretrained else None,
        "note": "Supplementary estimate; the held-out test split remains the reported result.",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--photos", type=Path, default=ROOT / "data/raw/egg_bites")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/metadata/photos.csv")
    parser.add_argument("--crops", type=Path, default=ROOT / "data/metadata/crops.json")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args(argv)
    try:
        result = crossval(args.photos, args.manifest, args.crops, args.folds)
    except (OSError, ValueError) as exc:
        sys.exit(f"Cross-validation stopped: {exc}")
    print(json.dumps({k: result[k] for k in ("folds", "roc_auc_acceptable", "at_threshold_0_5")},
                     indent=2))


if __name__ == "__main__":
    main()
