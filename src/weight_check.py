"""Check an egg bite's net food weight against the serving standard."""

import math
import json
from pathlib import Path

SETTINGS_PATH = Path(__file__).resolve().parents[1] / "config/weight-standards.json"


def load_standards(path: Path = SETTINGS_PATH) -> dict:
    """Load and validate the versioned weight settings, including demo status."""
    settings = json.loads(path.read_text())
    if not isinstance(settings, dict):
        raise ValueError("Weight settings must be a JSON object.")
    for key in ("min_g", "target_g", "max_g"):
        value = settings.get(key)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            raise ValueError(f"Set a finite positive value for {key}.")
    if not settings["min_g"] <= settings["target_g"] <= settings["max_g"]:
        raise ValueError("Weight limits must follow minimum <= target <= maximum.")
    if type(settings.get("confirmed")) is not bool or not settings.get("version"):
        raise ValueError("Settings need a version and a true/false confirmed field.")
    return settings


def check_weight(food_g: float, settings: dict | None = None) -> str:
    """Return the weight status for a finite, positive net weight in grams."""
    if isinstance(food_g, bool) or not isinstance(food_g, (int, float)):
        raise ValueError("Enter a numeric net food weight in grams.")
    if not math.isfinite(food_g) or food_g <= 0:
        raise ValueError("Weight must be a finite number greater than zero.")
    settings = load_standards() if settings is None else settings
    if food_g < settings["min_g"]:
        return "UNDERWEIGHT"
    if food_g > settings["max_g"]:
        return "OVERWEIGHT"
    return "WITHIN RANGE"


if __name__ == "__main__":
    for weight in (54.0, 55.0, 60.0, 70.0, 71.0):
        print(f"{weight:.1f} g: {check_weight(weight)}")
