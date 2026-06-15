"""Generate a simple PDF bill from cart line items (ReportLab)."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from typing import Dict, List

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def build_bill_pdf_bytes(
    cart_rows: List[Dict],
    subtotal: float,
    title: str = "Sales bill",
) -> bytes:
    """
    cart_rows: each dict has keys name, barcode, unit_price (float|None), quantity, line_total (float).
    Returns PDF file bytes.
    """
    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    y = height - 48
    c.setFont("Helvetica-Bold", 16)
    c.drawString(40, y, title)
    y -= 14
    c.setFont("Helvetica", 9)
    c.drawString(40, y, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    y -= 28

    c.setFont("Helvetica-Bold", 10)
    c.drawString(40, y, "Product")
    c.drawString(280, y, "Barcode")
    c.drawString(400, y, "Qty")
    c.drawString(440, y, "Unit")
    c.drawString(500, y, "Line")
    y -= 16
    c.setFont("Helvetica", 9)

    for row in cart_rows:
        name = str(row.get("name", ""))[:42]
        barcode = str(row.get("barcode", ""))[:14]
        qty = int(row.get("quantity", 0) or 0)
        unit = row.get("unit_price")
        line_total = float(row.get("line_total", 0.0) or 0.0)
        unit_s = f"{unit:.2f}" if isinstance(unit, (int, float)) else str(unit)
        if y < 72:
            c.showPage()
            y = height - 48
            c.setFont("Helvetica", 9)
        c.drawString(40, y, name)
        c.drawString(280, y, barcode)
        c.drawString(400, y, str(qty))
        c.drawString(440, y, unit_s)
        c.drawString(500, y, f"{line_total:.2f}")
        y -= 14

    y -= 10
    c.setFont("Helvetica-Bold", 11)
    c.drawString(400, y, "Total")
    c.drawString(500, y, f"{subtotal:.2f}")
    c.showPage()
    c.save()
    buffer.seek(0)
    return buffer.read()
