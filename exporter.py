"""Export detection results to CSV and PDF."""

from __future__ import annotations

import os
from typing import Dict, List

import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def flatten_results_for_export(results: List[Dict]) -> List[Dict]:
    """Convert nested detection payloads into tabular rows."""
    rows: List[Dict] = []
    for item in results:
        image_name = item.get("image_name", "unknown")
        detections = item.get("detections", [])
        if not detections:
            rows.append(
                {
                    "image_name": image_name,
                    "code_type": "N/A",
                    "code_value": "No code detected",
                    "product_name": "N/A",
                    "price": "N/A",
                    "brand": "N/A",
                }
            )
            continue

        for det in detections:
            product = det.get("product", {})
            rows.append(
                {
                    "image_name": image_name,
                    "code_type": det.get("type", "Unknown"),
                    "code_value": det.get("value", ""),
                    "product_name": product.get("name", "Unknown Product"),
                    "price": product.get("price", "N/A"),
                    "brand": product.get("brand", "N/A"),
                }
            )
    return rows


def export_to_csv(results: List[Dict], csv_path: str) -> str:
    """Save detection results to a CSV file."""
    rows = flatten_results_for_export(results)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    return csv_path


def export_to_pdf(results: List[Dict], pdf_path: str) -> str:
    """Create a PDF report from detection results."""
    rows = flatten_results_for_export(results)
    os.makedirs(os.path.dirname(pdf_path), exist_ok=True)

    c = canvas.Canvas(pdf_path, pagesize=A4)
    width, height = A4
    y = height - 40
    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, y, "Barcode/QR Detection Report")
    y -= 30
    c.setFont("Helvetica", 9)

    for row in rows:
        line = (
            f"Image: {row['image_name']} | Type: {row['code_type']} | "
            f"Value: {row['code_value']} | Product: {row['product_name']} | "
            f"Price: {row['price']} | Brand: {row['brand']}"
        )
        c.drawString(40, y, line[:160])
        y -= 16
        if y < 40:
            c.showPage()
            y = height - 40
            c.setFont("Helvetica", 9)

    c.save()
    return pdf_path
