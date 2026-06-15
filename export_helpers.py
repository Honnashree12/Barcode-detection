"""CSV export for cart / billing rows."""

from __future__ import annotations

import csv
import io
from typing import Any, Dict, List


def cart_to_csv_bytes(rows: List[Dict[str, Any]]) -> bytes:
    """UTF-8 CSV with header Product, Price, Qty, Line Total."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Product", "Price (₹)", "Qty", "Line Total (₹)"])
    for r in rows:
        w.writerow(
            [
                r.get("name", ""),
                r.get("price", ""),
                r.get("qty", ""),
                r.get("line_total", ""),
            ]
        )
    return buf.getvalue().encode("utf-8-sig")
