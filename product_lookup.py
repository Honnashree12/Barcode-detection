"""Resolve barcode strings to product metadata: local SQLite first, then optional API."""

from __future__ import annotations

from typing import Any, Dict, Optional

from barcode_api import fetch_openfoodfacts
from database import get_product, init_db

init_db()

_UNKNOWN: Dict[str, str] = {
    "name": "Unknown Product",
    "price": "N/A",
    "brand": "N/A",
}


def _format_inr(price_raw: Optional[float]) -> str:
    if price_raw is None:
        return "N/A"
    amount = float(price_raw)
    if amount.is_integer():
        return f"₹{int(amount)}"
    s = f"{amount:.2f}".rstrip("0").rstrip(".")
    return f"₹{s}"


def get_product_info(barcode: Optional[str], use_api: bool = True) -> Dict[str, Any]:
    """
    Local DB first (prices and overrides), then Open Food Facts for name/brand,
    then unknown fallback.
    """
    if not barcode:
        return dict(_UNKNOWN)

    code = str(barcode).strip()
    row = get_product(code)
    if row is not None:
        price_raw = row.get("price")
        return {
            "name": row["name"],
            "price": _format_inr(None if price_raw is None else float(price_raw)),
            "brand": row["brand"],
            "barcode": row["barcode"],
            "_price_amount": None if price_raw is None else float(price_raw),
            "_source": "local",
        }

    if use_api:
        api = fetch_openfoodfacts(code)
        if api:
            return {
                "name": api["name"],
                "price": "N/A",
                "brand": api["brand"],
                "barcode": code,
                "_price_amount": None,
                "_source": "api",
            }

    return dict(_UNKNOWN)
