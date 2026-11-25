"""Decode uploaded photos without changing or saving the original."""

from io import BytesIO
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError


def decode_photo(data: bytes, *, preview: bool = True) -> Image.Image:
    """Return an oriented RGB preview, including the primary image of MPO JPEGs."""
    if len(data) > 20 * 1024 * 1024:
        raise ValueError("Choose a photo smaller than 20 MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as source:
                # Some cameras store multiple JPEG pictures in a .jpg (MPO).
                # Pillow opens its primary picture, which is the intended preview.
                if source.format not in ("JPEG", "MPO", "PNG"):
                    raise ValueError(
                        f"This file contains {source.format or 'an unsupported format'} data. "
                        "Export it as JPEG or PNG; changing the filename alone won't convert it."
                    )
                if source.width * source.height > 25_000_000:
                    raise ValueError("Resize this photo to at most 25 megapixels.")
                photo = ImageOps.exif_transpose(source).convert("RGB")
                if preview:
                    photo.thumbnail((1600, 1600))
                return photo
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ValueError("This photo could not be opened. Try another JPEG or PNG.") from exc
