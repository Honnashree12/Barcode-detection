"""Shop branding and tax defaults (override via Streamlit secrets on deploy)."""

from __future__ import annotations

from typing import Any, Mapping, Optional

# Defaults work locally and on Streamlit Cloud when secrets are absent.
DEFAULT_SHOP_NAME = "Smart Mart"
DEFAULT_GST_RATE = 0.18  # 18%
DEFAULT_LOGO_PATH: Optional[str] = None  # optional path to PNG/JPG for future embedding


def load_shop_settings(secrets: Optional[Mapping[str, Any]] = None) -> dict:
    """
    Merge defaults with optional `st.secrets` keys:
    - SHOP_NAME
    - GST_RATE (e.g. 0.18)
    - LOGO_PATH
    """
    out = {
        "shop_name": DEFAULT_SHOP_NAME,
        "gst_rate": DEFAULT_GST_RATE,
        "logo_path": DEFAULT_LOGO_PATH,
    }
    if not secrets:
        return out
    if secrets.get("SHOP_NAME"):
        out["shop_name"] = str(secrets["SHOP_NAME"])
    if secrets.get("GST_RATE") is not None:
        try:
            out["gst_rate"] = float(secrets["GST_RATE"])
        except (TypeError, ValueError):
            pass
    if secrets.get("LOGO_PATH"):
        out["logo_path"] = str(secrets["LOGO_PATH"])
    return out
