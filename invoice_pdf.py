"""Invoice / receipt PDF (ReportLab) with GST breakdown."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from typing import Any, Dict, List, Optional

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def build_invoice_pdf_bytes(
    shop_name: str,
    invoice_no: str,
    lines: List[Dict[str, Any]],
    subtotal: float,
    gst_rate: float,
    gst_amount: float,
    grand_total: float,
    footer_note: str = "Thank you for shopping!",
) -> bytes:
    """
    lines: each dict supports keys name, price (unit), qty, line_total (optional).
    """
    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    y = height - 40

    c.setFont("Helvetica-Bold", 18)
    c.drawString(40, y, "Invoice / Receipt")
    y -= 22
    c.setFont("Helvetica-Bold", 12)
    c.drawString(40, y, shop_name)
    y -= 16
    c.setFont("Helvetica", 10)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.drawString(40, y, f"Date & Time: {now}")
    y -= 14
    c.drawString(40, y, f"Invoice Number: {invoice_no}")
    y -= 24

    c.setFont("Helvetica-Bold", 10)
    c.drawString(40, y, "Product")
    c.drawString(260, y, "Price (₹)")
    c.drawString(340, y, "Qty")
    c.drawString(400, y, "Total (₹)")
    y -= 14
    c.line(40, y, width - 40, y)
    y -= 10
    c.setFont("Helvetica", 9)

    for row in lines:
        if y < 100:
            c.showPage()
            y = height - 40
            c.setFont("Helvetica", 9)
        name = str(row.get("name", ""))[:48]
        price = row.get("price")
        qty = int(row.get("qty", 0) or 0)
        lt = row.get("line_total")
        if lt is None and isinstance(price, (int, float)):
            lt = float(price) * qty
        elif lt is None:
            lt = 0.0
        ps = f"{float(price):.2f}" if isinstance(price, (int, float)) else "—"
        c.drawString(40, y, name)
        c.drawString(260, y, ps)
        c.drawString(340, y, str(qty))
        c.drawString(400, y, f"{float(lt):.2f}")
        y -= 13

    y -= 10
    c.line(40, y, width - 40, y)
    y -= 18
    c.setFont("Helvetica-Bold", 10)
    c.drawString(300, y, "Subtotal")
    c.drawString(400, y, f"{subtotal:.2f}")
    y -= 14
    c.drawString(300, y, f"GST ({gst_rate * 100:.0f}%)")
    c.drawString(400, y, f"{gst_amount:.2f}")
    y -= 16
    c.drawString(300, y, "Grand Total")
    c.drawString(400, y, f"{grand_total:.2f}")
    y -= 28
    c.setFont("Helvetica-Oblique", 9)
    c.drawString(40, y, footer_note)

    c.save()
    buffer.seek(0)
    return buffer.read()
