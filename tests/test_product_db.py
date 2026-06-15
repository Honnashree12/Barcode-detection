"""Tests for product lookup behavior."""

from product_db import get_product_info


def test_known_product_lookup() -> None:
    info = get_product_info("012345678905")
    assert info["name"] == "Sparkling Water 500ml"
    assert info["brand"] == "AquaPure"


def test_unknown_product_lookup() -> None:
    info = get_product_info("UNKNOWN-CODE-123")
    assert info["name"] == "Unknown Product"
    assert info["price"] == "N/A"
