"""Local text recognition and conservative weight candidates (never weight estimation)."""

from io import BytesIO
import json
from pathlib import Path
import re
import subprocess

from PIL import Image
from src.scale_display import read_lit_display, read_scale_grams

READER = Path(__file__).resolve().parents[1] / "build/read_text"
PATTERN = re.compile(r"(?:weight\s*[:=]?\s*)?(\d+(?:[.,]\d+)?)\s*(g|grams?|kg|oz|ounces?)?", re.I)


def weight_candidates(lines: list[str]) -> list[tuple[float, str | None]]:
    """Accept entire numeric lines with optional units; don't guess missing units."""
    candidates = []
    for line in lines:
        match = PATTERN.fullmatch(line.strip())
        if not match:
            continue
        value = float(match[1].replace(",", "."))
        unit = match[2].lower() if match[2] else None
        unit = "g" if unit in ("g", "gram", "grams") else unit
        unit = "oz" if unit in ("ounce", "ounces") else unit
        candidate = (value, unit)
        if 0 < value <= 100000 and candidate not in candidates:
            candidates.append(candidate)
    return candidates


def read_weight_candidates(photo: Image.Image) -> list[tuple[float, str | None]]:
    """Read the scale in the photo; returns [(value, unit)] for the user to check.

    1. The scale-display reader, which also confirms the "g" unit mark.
    2. The older upright-only digit reader (unit unknown, so the user picks it).
    3. The Mac's Vision OCR for other displays (raises ValueError off a Mac).
    """
    grams = read_scale_grams(photo)
    if grams is not None:
        return [(float(grams), "g")]
    display = read_lit_display(photo)
    if display is not None and len(display.replace(".", "")) >= 2:
        return [(float(display), None)]
    return weight_candidates(read_photo_text(photo))


def read_photo_text(photo: Image.Image) -> list[str]:
    """Return raw recognized lines so a failed reading can be diagnosed."""
    if not READER.is_file():
        raise ValueError("Photo reader is unavailable on this computer. Enter the weight or skip it.")
    buffer = BytesIO()
    photo.save(buffer, format="PNG")
    try:
        result = subprocess.run([str(READER)], input=buffer.getvalue(),
                                capture_output=True, timeout=30, check=True)
        return json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise ValueError("Could not read this photo. Enter the weight or skip it.") from exc


def to_grams(value: float, unit: str) -> float:
    """Convert an explicitly selected unit to grams."""
    return round(value * {"g": 1, "kg": 1000, "oz": 28.349523125}[unit], 4)
