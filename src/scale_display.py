"""Read the blue-lit seven-segment display of the kitchen scale from a photo."""
from collections import Counter

import numpy as np
from PIL import Image
from scipy import ndimage

SEGMENTS = {
    (1, 1, 1, 0, 1, 1, 1): '0', (0, 0, 1, 0, 0, 1, 0): '1',
    (1, 0, 1, 1, 1, 0, 1): '2', (1, 0, 1, 1, 0, 1, 1): '3',
    (0, 1, 1, 1, 0, 1, 0): '4', (1, 1, 0, 1, 0, 1, 1): '5',
    (1, 1, 0, 1, 1, 1, 1): '6', (1, 0, 1, 0, 0, 1, 0): '7',
    (1, 1, 1, 1, 1, 1, 1): '8', (1, 1, 1, 1, 0, 1, 1): '9',
}


def runs(values, gap=3):
    """Group occupied indices separated by at most gap empty pixels."""
    indices = np.flatnonzero(values)
    if not len(indices):
        return []
    groups = np.split(indices, np.where(np.diff(indices) > gap + 1)[0] + 1)
    return [(int(g[0]), int(g[-1]) + 1) for g in groups]


def read_lit_display(photo: Image.Image) -> str | None:
    """Read a supported illuminated display; reject unknown segment patterns."""
    image = photo.copy()
    image.thumbnail((1600, 1600))
    pixels = np.asarray(image.convert('RGB')).astype(int)
    red, green, blue = pixels.transpose(2, 0, 1)
    glow = (blue-red > 35) & (blue-green > 10) & (blue > 180)
    y, x = np.where(glow)
    if len(x) < 100:
        return None
    roi = pixels[y.min():y.max()+1, x.min():x.max()+1]
    mask = (roi[:,:,0] > 180) & (roi[:,:,1] > 225) & (roi[:,:,2] > 235)
    bands = runs(mask.sum(axis=1) >= 3, gap=2)
    if not bands:
        return None
    top, bottom = max(bands, key=lambda p: p[1]-p[0])
    height = bottom-top
    if height < 30:
        return None
    mask = mask[top:bottom]
    groups = runs(mask.sum(axis=0) >= 2, gap=3)
    digits = []
    for left, right in groups:
        digit = mask[:,left:right]
        ys, xs = np.where(digit)
        if not len(ys):
            continue
        if ys.max()-ys.min() < height*.6:
            # Preserve small decimal points instead of silently dropping them.
            if ys.min() > height*.7 and 2 <= right-left <= height*.15:
                digits.append('.')
                continue
            return None
        if (right-left)/height < .22:
            digits.append('1')
            continue
        regions = [(0.2,0,.8,.18),(0,.15,.3,.45),(.7,.15,1,.45),
                   (.2,.42,.55,.58),(0,.55,.3,.85),(.7,.55,1,.85),(.2,.82,.8,1)]
        h,w = digit.shape
        pattern = tuple(int(digit[int(y1*h):max(int(y2*h),int(y1*h)+1),
                                  int(x1*w):max(int(x2*w),int(x1*w)+1)].mean() > .18)
                        for x1,y1,x2,y2 in regions)
        if pattern not in SEGMENTS:
            return None
        digits.append(SEGMENTS[pattern])
    text = ''.join(digits)
    return text if text and text.count('.') <= 1 and not text.startswith('.') and not text.endswith('.') else None


# Sampling boxes (x1, y1, x2, y2 as fractions of a digit) for the seven segments
# a, f, b, g, e, c, d, in the order SEGMENTS uses.
REGIONS = [(.2, 0, .8, .18), (0, .15, .3, .45), (.7, .15, 1, .45), (.2, .42, .8, .58),
           (0, .55, .3, .85), (.7, .55, 1, .85), (.2, .82, .8, 1)]


def _display_regions(photo: Image.Image, limit: int = 4):
    """Crops of the largest blue glows, biggest first.

    The scale's backlit display is usually the biggest glow, but a cool shadow or
    a lit button can be bigger, so a few candidates are tried.
    """
    small = photo.copy()
    small.thumbnail((1600, 1600))
    pixels = np.asarray(small.convert("RGB")).astype(int)
    red, green, blue = pixels[..., 0], pixels[..., 1], pixels[..., 2]
    glow = (blue - red > 30) & (blue - green > 5) & (blue > 120)
    if glow.sum() < 100:
        return
    labels, count = ndimage.label(ndimage.binary_dilation(glow, iterations=15))
    sizes = ndimage.sum(glow, labels, range(1, count + 1))
    for index in np.argsort(sizes)[::-1][:limit]:
        if sizes[index] < 100:
            break
        ys, xs = np.where(labels == index + 1)
        yield pixels[max(ys.min() - 10, 0):ys.max() + 10, max(xs.min() - 10, 0):xs.max() + 10]


def _lit_masks(region: np.ndarray):
    """Candidate masks of lit (near-white) segments under a few brightness cut-offs."""
    whiteness = region.min(axis=2)
    for fraction in (0.9, 0.8, 0.95):
        cutoff = max(np.percentile(whiteness, 97) * fraction, 140)
        yield ndimage.binary_opening(whiteness >= cutoff, iterations=1)
    yield (region[..., 0] > 180) & (region[..., 1] > 225) & (region[..., 2] > 235)


def _unit_mark(area: np.ndarray, height: int) -> bool:
    """True when the area holds a small separate blob such as the printed "g"."""
    if area.size == 0 or not area.any():
        return False
    labels, count = ndimage.label(area)
    for index in range(1, count + 1):
        ys, xs = np.where(labels == index)
        if (len(ys) >= 3 and np.ptp(ys) + 1 < height * .5 and np.ptp(xs) + 1 < height * .5
                and ys.min() < height * .5):
            return True
    return False


def _decode_upright(mask: np.ndarray) -> str | None:
    """Digits of an upright display: the "g" must sit just below them, not above."""
    bands = runs(mask.sum(axis=1) >= 2, gap=2)
    if not bands:
        return None
    top, bottom = max(bands, key=lambda band: band[1] - band[0])
    height = bottom - top
    if height < 20:
        return None
    columns = np.flatnonzero(mask[top:bottom].sum(axis=0))
    left_edge, right_edge = columns.min(), columns.max() + 1
    reach = int(height * .8)
    if not _unit_mark(mask[bottom + 1:bottom + 1 + reach, left_edge:right_edge], height):
        return None
    if _unit_mark(mask[max(top - reach, 0):top, left_edge:right_edge][::-1], height):
        return None
    band = mask[top:bottom]
    digits = []
    for left, right in runs(band.sum(axis=0) >= 1, gap=max(2, height // 12)):
        digit = band[:, left:right]
        ys, _ = np.where(digit)
        if ys.max() - ys.min() < height * .6:
            continue  # the unit mark or a speck, not a digit
        if (right - left) / height < .25:
            digits.append("1")
            continue
        h, w = digit.shape
        pattern = tuple(int(digit[int(y1 * h):max(int(y2 * h), int(y1 * h) + 1),
                                  int(x1 * w):max(int(x2 * w), int(x1 * w) + 1)].mean() > .3)
                        for x1, y1, x2, y2 in REGIONS)
        if pattern not in SEGMENTS:
            return None
        digits.append(SEGMENTS[pattern])
    return "".join(digits) or None


def read_scale_grams(photo: Image.Image) -> int | None:
    """Read whole grams from this scale's display, upright or turned sideways.

    The scale shows grams with a small lit "g" under the digits (it is not a
    decimal point: "6 8 g" means 68 g). Each brightness cut-off and rotation that
    decodes with the "g" below the digits casts a vote; the most common reading
    wins. Returns None rather than guess when nothing decodes.
    """
    for region in _display_regions(photo):
        votes = []
        for mask in _lit_masks(region):
            for turns in (0, 1, 3, 2):
                text = _decode_upright(np.rot90(mask, turns))
                if text and 2 <= len(text) <= 4 and not text.startswith("0"):
                    votes.append(text)
        if votes:
            return int(Counter(votes).most_common(1)[0][0])
    return None
