"""Tests for export flattening logic."""

import pytest

pytest.importorskip("reportlab")

from exporter import flatten_results_for_export


def test_flatten_results_with_detection() -> None:
    rows = flatten_results_for_export(
        [
            {
                "image_name": "img1.png",
                "detections": [
                    {
                        "type": "QRCODE",
                        "value": "QR:WELCOME-STORE",
                        "product": {"name": "Store Welcome Offer", "price": "N/A", "brand": "PromoCode"},
                    }
                ],
            }
        ]
    )
    assert len(rows) == 1
    assert rows[0]["image_name"] == "img1.png"
    assert rows[0]["code_type"] == "QRCODE"


def test_flatten_results_without_detection() -> None:
    rows = flatten_results_for_export([{"image_name": "img2.png", "detections": []}])
    assert len(rows) == 1
    assert rows[0]["code_value"] == "No code detected"
