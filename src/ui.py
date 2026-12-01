"""Shared look for the Streamlit pages: sidebar navigation and the result badge."""

from __future__ import annotations

import streamlit as st

# Icon paths are 24x24 strokes; colours match the dark theme in .streamlit/config.toml.
_BADGES = {
    "PASS": ("#3FB37F", "Good to serve", '<path d="M5 12.5l4.5 4.5L19 7.5"/>'),
    "REVIEW": ("#E5534B", "Hold for a second look", '<path d="M6.5 6.5l11 11M17.5 6.5l-11 11"/>'),
    "NOT READY": ("#8A8F98", "Can't decide yet", '<path d="M12 7v6.5"/><path d="M12 17.2v.3"/>'),
}


def verdict_badge(status: str) -> str:
    """HTML for a large check (PASS), X (REVIEW) or ! (NOT READY) with the status word."""
    colour, subtitle, icon = _BADGES.get(status, _BADGES["NOT READY"])
    return f"""
<div role="img" aria-label="{status}" style="display:flex;align-items:center;gap:24px;padding:12px 0 12px 10px;">
  <div style="flex:none;width:92px;height:92px;border-radius:50%;background:{colour};
              display:flex;align-items:center;justify-content:center;
              box-shadow:0 0 0 7px {colour}33;">
    <svg width="54" height="54" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF"
         stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round">{icon}</svg>
  </div>
  <div>
    <div style="font-size:2.6rem;font-weight:700;line-height:1;color:{colour};
                letter-spacing:.02em;">{status}</div>
    <div style="font-size:1.05rem;opacity:.8;margin-top:6px;">{subtitle}</div>
  </div>
</div>"""


# Kitchens + Kocktails look: near-black, glowing gold, serif headings (Playfair
# Display) with Inter for text. Without internet the fonts fall back to Georgia/system.
BRAND_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, p, label, input, button { font-family: 'Inter', system-ui, sans-serif; }
h1, h2, h3, .brand-serif { font-family: 'Playfair Display', Georgia, serif !important;
  color: #D4AE62 !important; letter-spacing: .005em; }
h1 { font-weight: 600 !important; text-shadow: 0 0 24px rgba(212,174,98,.25); }
[data-testid="stAppViewContainer"] { background:
  radial-gradient(1200px 600px at 85% -10%, rgba(201,164,92,.10), transparent 60%), #121313; }
[data-testid="stSidebar"] { background: #0D0E0E; border-right: 1px solid rgba(201,164,92,.25); }
[data-testid="stVerticalBlockBorderWrapper"] { border-color: rgba(201,164,92,.45) !important;
  box-shadow: 0 0 18px rgba(201,164,92,.08); border-radius: 14px; }
[data-testid="stMetricValue"] { font-family: 'Playfair Display', Georgia, serif; color: #EDE6D6; }
.stButton button[kind="primary"] { background: linear-gradient(180deg,#D9B66B,#B8914A);
  color: #121313; border: 0; font-weight: 600; letter-spacing: .02em; }
[data-testid="stExpander"] details { border-color: rgba(201,164,92,.30); }
[data-testid="stAlertContentInfo"], [data-testid="stAlertContainer"] { color: #EDE6D6 !important; }
div[data-testid="stAlert"] > div { background: rgba(201,164,92,.10) !important;
  border-left: 3px solid #C9A45C; color: #EDE6D6 !important; }
div[data-testid="stAlert"] p { color: #EDE6D6 !important; }
hr { border-color: rgba(201,164,92,.25); }
.brand-eyebrow { color: #C9A45C; letter-spacing: .22em; font-size: .78rem; font-weight: 600; }
</style>
"""


def eyebrow(text: str) -> None:
    """Small gold all-caps line above a page title."""
    st.markdown(f"<div class='brand-eyebrow'>{text}</div>", unsafe_allow_html=True)


def phone_link() -> None:
    """Collapsed sidebar item with a QR code of this app's current network address.

    Shown only when the page is open on this computer, not when already on a phone.
    """
    from src.phone import is_local_viewer, network_url, qr_png
    try:
        headers = st.context.headers
        if not is_local_viewer(headers.get("Host"), headers.get("User-Agent")):
            return
        url = network_url(int(st.get_option("server.port") or 8501))
    except (AttributeError, KeyError, RuntimeError, ValueError):
        return
    if not url:
        return
    with st.expander("Open on your phone", icon=":material/qr_code_2:"):
        st.image(qr_png(url), width=180)
        st.caption(f"Scan with your phone camera (same Wi-Fi).  \n{url}")


def sidebar() -> None:
    """Brand styles, sidebar title and page links (file-name navigation is hidden)."""
    st.markdown(BRAND_CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown(
            "<div class='brand-eyebrow'>KITCHENS + KOCKTAILS</div>"
            "<div class='brand-serif' style='font-size:1.6rem;font-weight:600;margin-top:2px;'>"
            "PlateCheck AI</div>"
            "<div style='opacity:.65;font-size:.85rem;margin:2px 0 14px;'>"
            "Egg bite quality check</div>", unsafe_allow_html=True)
        st.page_link("app.py", label="Check an egg bite", icon=":material/egg:")
        st.page_link("pages/1_Evaluation.py", label="Model evaluation", icon=":material/insights:")
        phone_link()
        st.divider()
        st.caption("Student proof of concept for Kitchens + Kocktails")
