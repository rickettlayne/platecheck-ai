"""Import the owner's photos into data/ for training, matched by content hash.

Usage:
    .venv/bin/python scripts/import_photos.py SOURCE [SOURCE ...]

Each SOURCE is a folder or .zip of photos (e.g. PlateCheckAI.zip and
PlateCheckAIMoreDefects.zip). Photos are matched to config/photos_v3.csv by
sha256, so original camera names such as "Photo Nov 30 2026 ….jpg" are copied
unchanged under their manifest name (egg_042.jpg …). Writes
data/metadata/photos.csv and copies the reviewed crops from
config/photo-crops.json to data/metadata/crops.json.
"""

import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import ROOT, read_manifest, write_manifest  # noqa: E402

MANIFEST = ROOT / "config/photos_v3.csv"
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png"}


def source_photos(source: Path):
    """Yield (name, bytes) for every photo in a folder or zip, skipping macOS metadata."""
    if source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as archive:
            for info in archive.infolist():
                name = Path(info.filename)
                if (name.suffix.lower() in PHOTO_SUFFIXES and "__MACOSX" not in name.parts
                        and not name.name.startswith("._")):
                    yield info.filename, archive.read(info)
    elif source.is_dir():
        for path in sorted(source.rglob("*")):
            if path.suffix.lower() in PHOTO_SUFFIXES and not path.name.startswith("._"):
                yield str(path), path.read_bytes()
    else:
        raise SystemExit(f"Not a folder or .zip: {source}")


def import_sources(sources: list[Path], manifest: Path = MANIFEST) -> int:
    """Copy every manifest photo found in the sources; stop if any is missing."""
    rows = read_manifest(manifest)
    wanted = {row["sha256"]: row["filename"] for row in rows}
    raw = ROOT / "data/raw/egg_bites"
    raw.mkdir(parents=True, exist_ok=True)
    found = set()
    for source in sources:
        for _, data in source_photos(source):
            digest = hashlib.sha256(data).hexdigest()
            if digest in wanted and digest not in found:
                (raw / wanted[digest]).write_bytes(data)
                found.add(digest)
    missing = [name for digest, name in wanted.items() if digest not in found]
    if missing:
        raise SystemExit(f"{len(missing)} manifest photos not found in the sources: "
                         + ", ".join(sorted(missing)))
    write_manifest(rows, ROOT / "data/metadata/photos.csv")
    crops = ROOT / "config/photo-crops.json"
    if crops.is_file():
        shutil.copy2(crops, ROOT / "data/metadata/crops.json")
    return len(found)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    count = import_sources([Path(arg).expanduser() for arg in sys.argv[1:]])
    print(f"Imported {count} photos into data/raw/egg_bites.")
