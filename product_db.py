"""Mock product database for barcode/QR product lookup."""

from __future__ import annotations

from typing import Dict


PRODUCT_DB: Dict[str, Dict[str, str]] = {
    "8901030899993": {"name": "Classic Milk Chocolate", "price": "$1.99", "brand": "SweetBite"},
    "012345678905": {"name": "Sparkling Water 500ml", "price": "$0.99", "brand": "AquaPure"},
    "123456789012": {"name": "Organic Oats 1kg", "price": "$4.50", "brand": "NatureNest"},
    "9780306406157": {"name": "Data Science Handbook", "price": "$29.00", "brand": "TechReads"},
    "QR:WELCOME-STORE": {"name": "Store Welcome Offer", "price": "N/A", "brand": "PromoCode"},
}


def get_product_info(code_value: str) -> Dict[str, str]:
    """Return product details for a code value or an unknown fallback."""
    if code_value in PRODUCT_DB:
        return PRODUCT_DB[code_value]

    return {
        "name": "Unknown Product",
        "price": "N/A",
        "brand": "N/A",
    }
