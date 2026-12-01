"""Start PlateCheck and print a QR code of its network address for a phone.

Usage (from the project folder): .venv/bin/python scripts/start.py
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.phone import network_url  # noqa: E402

PORT = 8501
url = network_url(PORT)
if url:
    import segno
    print("\nScan with your phone (same Wi-Fi) to open PlateCheck:\n")
    segno.make(url, error="m").terminal(compact=True)
    print(f"\n  {url}\n")
else:
    print("\nNo network connection found; open http://localhost:8501 on this computer.\n")
sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
                          "--server.port", str(PORT)], cwd=ROOT))
