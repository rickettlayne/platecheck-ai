"""Open the app on a phone: work out this computer's network address and draw a QR code.

The address is found fresh each time (it changes between Wi-Fi networks), using only
the local network settings; nothing is sent anywhere and no web service is used.
"""

from __future__ import annotations

import io
import socket


def lan_ip() -> str | None:
    """This computer's address on the local network, or None when offline."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("10.255.255.255", 1))  # UDP connect sends no packets
            address = probe.getsockname()[0]
    except OSError:
        return None
    return None if address.startswith("127.") else address


def network_url(port: int = 8501) -> str | None:
    """The URL a phone on the same Wi-Fi can open, or None."""
    address = lan_ip()
    return f"http://{address}:{port}" if address else None


def qr_png(text: str, scale: int = 8) -> bytes:
    """A QR code for text as PNG bytes (dark modules on white, for any phone camera)."""
    import segno
    buffer = io.BytesIO()
    segno.make(text, error="m").save(buffer, kind="png", scale=scale, border=2)
    return buffer.getvalue()


def is_local_viewer(host: str | None, user_agent: str | None) -> bool:
    """True when the page is being viewed on this computer, not already on a phone."""
    agent = (user_agent or "").lower()
    if any(word in agent for word in ("iphone", "android", "mobile", "ipad")):
        return False
    return (host or "").split(":")[0] in ("localhost", "127.0.0.1", "::1", "[::1]", "")
