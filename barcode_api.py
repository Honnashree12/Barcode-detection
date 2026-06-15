"""Optional online product lookup by barcode (fallback when local DB has no row)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

# Open Food Facts — no API key; good for packaged food EAN-13 worldwide.
OPENFOODFACTS_URL = "https://world.openfoodfacts.org/api/v0/product/{barcode}.json"


def fetch_openfoodfacts(barcode: str, timeout: float = 8.0) -> Optional[Dict[str, Any]]:
    """
    Return {name, brand, source} or None.
    Price is not provided by OFF; caller should use local DB or manual entry.
    """
    code = str(barcode).strip()
    if not code or not code.isdigit():
        return None
    url = OPENFOODFACTS_URL.format(barcode=code)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "SmartBilling/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None

    if payload.get("status") != 1:
        return None
    prod = payload.get("product") or {}
    name = (prod.get("product_name") or prod.get("product_name_en") or "").strip()
    brand = (prod.get("brands") or "").split(",")[0].strip()
    if not name and not brand:
        return None
    if not name:
        name = "Unknown (API)"
    return {
        "name": name[:200],
        "brand": brand or "—",
        "source": "Open Food Facts",
    }
