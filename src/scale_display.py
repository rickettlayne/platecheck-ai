"""Experimental reader for bright seven-segment digits on a blue-lit scale."""
import numpy as np
from PIL import Image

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
