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


def sidebar() -> None:
    """Brand and page links; the default file-name navigation is hidden in config.toml."""
    with st.sidebar:
        st.markdown(
            "<div style='font-size:1.35rem;font-weight:700;letter-spacing:.01em;'>"
            "🍽️ PlateCheck AI</div>"
            "<div style='opacity:.65;font-size:.85rem;margin:2px 0 14px;'>"
            "Egg bite quality check</div>", unsafe_allow_html=True)
        st.page_link("app.py", label="Check an egg bite", icon=":material/egg:")
        st.page_link("pages/1_Evaluation.py", label="Model evaluation", icon=":material/insights:")
        st.divider()
        st.caption("Student proof of concept for Kitchens + Kocktails")
