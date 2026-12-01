"""Evaluate the saved model once on the held-out test split.

Usage: .venv/bin/python -m src.evaluate --photos data/raw/egg_bites
Writes results/evaluation/metrics.json, confusion_matrix.png and test_predictions.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from src.dataset import ROOT, apply_crop, load_crops, read_manifest
from src.model import MODEL_DIR, AppearanceModel
from src.train import SPLIT_MANIFEST, open_photo

EVAL_DIR = ROOT / "results/evaluation"


def evaluate(photo_dir: Path, split_manifest: Path = SPLIT_MANIFEST,
             crops_path: Path = ROOT / "data/metadata/crops.json",
             model_dir: Path = MODEL_DIR, out_dir: Path = EVAL_DIR, split: str = "test") -> dict:
    """Score one split with the frozen threshold and compare with a majority baseline."""
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    model = AppearanceModel(model_dir)
    rows = read_manifest(split_manifest)
    crops = load_crops(crops_path)
    test = [r for r in rows if r["split"] == split]
    train = [r for r in rows if r["split"] == "train"]
    if not test:
        raise ValueError(f"No photos in the {split} split.")
    train_ids = {r["sha256"] for r in train}
    if any(r["sha256"] in train_ids for r in test):
        raise ValueError("A test image also appears in training.")
    images = [apply_crop(open_photo(Path(photo_dir) / r["filename"]), crops.get(r["sha256"]))
              for r in test]
    scores = model.acceptable_scores(images)
    positive, classes = model.metadata["positive_class"], model.classes
    other = classes[1 - classes.index(positive)]
    truth = [r["appearance_label"] for r in test]
    predicted = [positive if s >= model.threshold else other for s in scores]
    majority = Counter(r["appearance_label"] for r in train).most_common(1)[0][0]
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=classes, zero_division=0)
    metrics = {
        "model_version": model.version, "split": split, "threshold": model.threshold,
        "test_images": len(test),
        "test_groups": len({r.get("batch_id") or r.get("sample_id") or r["sha256"] for r in test}),
        "class_counts": dict(Counter(truth)),
        "accuracy": accuracy_score(truth, predicted),
        "per_class": {c: {"precision": float(p), "recall": float(r), "f1": float(f),
                          "support": int(n)}
                      for c, p, r, f, n in zip(classes, precision, recall, f1, support)},
        "confusion_matrix": {"labels": classes,
                             "rows_true_cols_predicted":
                                 confusion_matrix(truth, predicted, labels=classes).tolist()},
        "majority_baseline": {"always_predicts": majority,
                              "accuracy": accuracy_score(truth, [majority] * len(truth))},
        "note": "Small test sets give unstable estimates; scores are not calibrated probabilities.",
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(out_dir / "test_predictions.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "sha256", "true_label", "predicted_label", "acceptable_score"])
        for row, label, score in zip(test, predicted, scores):
            writer.writerow([row["filename"], row["sha256"], row["appearance_label"], label,
                             f"{score:.4f}"])
    plot_confusion(metrics, out_dir / "confusion_matrix.png")
    return metrics


def plot_confusion(metrics: dict, path: Path) -> None:
    """Save a labeled confusion-matrix figure for the report."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"acceptable": "Acceptable", "appearance_review": "Needs review"}
    labels = [names.get(c, c) for c in metrics["confusion_matrix"]["labels"]]
    matrix = metrics["confusion_matrix"]["rows_true_cols_predicted"]
    figure, axis = plt.subplots(figsize=(5.5, 4.5))
    axis.imshow(matrix, cmap="Oranges")
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            axis.text(j, i, str(value), ha="center", va="center", fontsize=14)
    axis.set_xticks(range(len(labels)), labels)
    axis.set_yticks(range(len(labels)), labels)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title(f"Test set (n={metrics['test_images']})")
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--photos", type=Path, default=ROOT / "data/raw/egg_bites")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    args = parser.parse_args(argv)
    try:
        metrics = evaluate(args.photos, split=args.split)
    except (OSError, ValueError, FileNotFoundError) as exc:
        sys.exit(f"Evaluation stopped: {exc}")
    print(json.dumps({k: metrics[k] for k in ("accuracy", "majority_baseline", "per_class")},
                     indent=2))


if __name__ == "__main__":
    main()
