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

from src.dataset import (ROOT, group_keys, labeled_rows, load_crops, load_model_settings,
                         read_manifest)
from src.model import eval_transform
from src.train import PhotoDataset, fit_head, set_seed


def crossval(photo_dir: Path, manifest: Path, crops_path: Path | None = None, folds: int = 5,
             out: Path = ROOT / "results/evaluation/crossval.json", settings: dict | None = None,
             pretrained: bool = True, threshold: float | None = None) -> dict:
    """Pooled out-of-fold scores, recall per class at 0.5 (and the model's threshold), ROC AUC."""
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
    if threshold is not None:
        passed = [s >= threshold for s in scores]
        result["at_model_threshold"] = {
            "threshold": threshold,
            "acceptable_passed": sum(p for p, t in zip(passed, truth) if t),
            "acceptable_total": sum(truth),
            "review_caught": sum(not p for p, t in zip(passed, truth) if not t),
            "review_total": len(truth) - sum(truth),
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--photos", type=Path, default=ROOT / "data/raw/egg_bites")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/metadata/photos.csv")
    parser.add_argument("--crops", type=Path, default=None)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args(argv)
    try:
        from src.model import owner_pass_threshold
        meta = ROOT / "models/appearance.json"
        threshold = owner_pass_threshold()
        if threshold is None and meta.is_file():
            threshold = json.loads(meta.read_text())["threshold"]
        result = crossval(args.photos, args.manifest, args.crops, args.folds, threshold=threshold)
    except (OSError, ValueError) as exc:
        sys.exit(f"Cross-validation stopped: {exc}")
    print(json.dumps({k: result[k] for k in ("folds", "roc_auc_acceptable", "at_threshold_0_5")}
                     | {k: result[k] for k in ("at_model_threshold",) if k in result},
                     indent=2))


if __name__ == "__main__":
    main()
