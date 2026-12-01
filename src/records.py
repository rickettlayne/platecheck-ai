"""Save one complete local record per explicit check."""

from __future__ import annotations

import csv
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from src.dataset import ROOT

RESULTS_DIR = ROOT / "results"
FIELDS = ["run_id", "timestamp", "image_sha256", "model_version", "settings_version",
          "crop", "appearance_label", "appearance_score", "net_food_g", "weight_status", "weight_source",
          "decision", "reasons"]


def save_prediction(record: dict, results_dir: Path = RESULTS_DIR,
                    camera_image: bytes | None = None) -> dict:
    """Append a record to predictions.csv; save a camera snapshot only for this check."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    row = {"run_id": uuid.uuid4().hex[:12],
           "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
    row["crop"] = json.dumps(row.get("crop")) if row.get("crop") is not None else ""
    row["reasons"] = " | ".join(row.get("reasons") or [])
    if camera_image is not None:
        captures = results_dir / "captures"
        captures.mkdir(exist_ok=True)
        suffix = ".png" if camera_image.startswith(b"\x89PNG") else ".jpg"
        (captures / f"{row['run_id']}{suffix}").write_bytes(camera_image)
    path = results_dir / "predictions.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in FIELDS})
    return row
