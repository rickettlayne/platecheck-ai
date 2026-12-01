"""Find the egg bite in a snapshot and crop to it, so no manual crop is needed."""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage

# The square crop's side is this many times the egg bite's larger dimension,
# matching the margin of the hand-reviewed training crops.
MARGIN = 1.6


def food_mask(photo: Image.Image, size: int = 400) -> tuple[np.ndarray, float]:
    """Mask of warm, saturated (yellow/orange/brown) pixels in a small copy of the photo."""
    small = photo.convert("RGB")
    scale = size / max(small.size)
    small = small.resize((max(1, round(small.width * scale)), max(1, round(small.height * scale))))
    hsv = np.asarray(small.convert("HSV")).astype(float) / 255
    hue, sat, val = hsv[..., 0] * 360, hsv[..., 1], hsv[..., 2]
    # Warm lighting tints the whole counter, so the cut-off rises with the photo's
    # typical saturation; the egg bite stays clearly more saturated than its surroundings.
    cutoff = max(.28, float(np.median(sat)) + .22)
    mask = (hue >= 12) & (hue <= 65) & (sat >= cutoff) & (val >= .25)
    mask = ndimage.binary_opening(mask, iterations=1)
    mask = ndimage.binary_closing(mask, iterations=3)
    return ndimage.binary_fill_holes(mask), scale


def find_egg_bite(photo: Image.Image) -> dict | None:
    """Normalized square crop around the largest warm-coloured blob, or None."""
    mask, scale = food_mask(photo)
    labels, count = ndimage.label(mask)
    if not count:
        return None
    sizes = ndimage.sum(mask, labels, range(1, count + 1))
    biggest = int(np.argmax(sizes)) + 1
    if sizes[biggest - 1] < mask.size * .002:
        return None
    ys, xs = np.where(labels == biggest)
    width, height = photo.size
    cx, cy = (xs.min() + xs.max() + 1) / 2 / scale, (ys.min() + ys.max() + 1) / 2 / scale
    blob = max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) / scale
    side = min(blob * MARGIN, width, height)
    left = min(max(cx - side / 2, 0), width - side)
    top = min(max(cy - side / 2, 0), height - side)
    return {"left": left / width, "top": top / height,
            "width": side / width, "height": side / height}
