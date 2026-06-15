"""
Smart billing Streamlit app: Scan, Cart, Billing, Dashboard, History, Admin.

Compatible with existing decoder.py / detector.py pipeline.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from database import (
    add_product,
    delete_product,
    dashboard_stats,
    get_history,
    init_db,
    list_products,
    next_invoice_number,
    save_history,
)
from decoder import filter_valid_barcodes
from detector import DetectorConfig, detect_codes_from_image
from export_helpers import cart_to_csv_bytes
from invoice_pdf import build_invoice_pdf_bytes
from ocr_helper import tesseract_available, try_read_expiry_date, try_read_price_from_region
from product_lookup import get_product_info
from shop_config import load_shop_settings


# -----------------------------------------------------------------------------
# Image loading
# -----------------------------------------------------------------------------


def _uploaded_to_bgr(uploaded_file) -> np.ndarray:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode uploaded image.")
    return image


def _camera_to_bgr(camera_file) -> np.ndarray:
    file_bytes = np.asarray(bytearray(camera_file.getvalue()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode camera frame.")
    return image


# -----------------------------------------------------------------------------
# Session state — cart: [{"name", "price", "qty", "barcode", "brand"}]
# -----------------------------------------------------------------------------


def _get_secrets() -> Optional[Dict[str, Any]]:
    try:
        return dict(st.secrets)  # type: ignore[arg-type]
    except Exception:
        return None


def _ensure_session() -> None:
    if "cart" not in st.session_state:
        st.session_state.cart: List[Dict[str, Any]] = []
    else:
        # Migrate older cart shapes if present.
        normalized: List[Dict[str, Any]] = []
        for item in st.session_state.cart:
            if "qty" in item and "name" in item:
                normalized.append(
                    {
                        "barcode": str(item.get("barcode", "")),
                        "name": str(item.get("name", "")),
                        "price": item.get("price"),
                        "qty": int(item.get("qty", 1)),
                        "brand": str(item.get("brand", "")),
                    }
                )
            elif "quantity" in item:
                normalized.append(
                    {
                        "barcode": str(item.get("barcode", "")),
                        "name": str(item.get("name", "")),
                        "price": item.get("price_amount"),
                        "qty": int(item.get("quantity", 1)),
                        "brand": str(item.get("brand", "")),
                    }
                )
        if normalized:
            st.session_state.cart = normalized


def _money(amount: Optional[float]) -> str:
    if amount is None:
        return "N/A"
    if float(amount).is_integer():
        return f"₹{int(amount)}"
    s = f"{float(amount):.2f}".rstrip("0").rstrip(".")
    return f"₹{s}"


def cart_find_index(barcode: str) -> int:
    _ensure_session()
    code = str(barcode).strip()
    for i, line in enumerate(st.session_state.cart):
        if str(line.get("barcode", "")).strip() == code:
            return i
    return -1


def add_to_cart(product: Dict[str, Any], barcode: str) -> bool:
    """
    Add line or merge by barcode. Returns True if merged (duplicate).
    """
    _ensure_session()
    code = str(barcode).strip()
    price = product.get("_price_amount")
    if not isinstance(price, (int, float)):
        price = None
    name = str(product.get("name", "Unknown Product"))
    brand = str(product.get("brand", "N/A"))

    idx = cart_find_index(code)
    if idx >= 0:
        st.session_state.cart[idx]["qty"] = int(st.session_state.cart[idx]["qty"]) + 1
        return True

    st.session_state.cart.append(
        {
            "barcode": code,
            "name": name,
            "price": float(price) if isinstance(price, (int, float)) else None,
            "qty": 1,
            "brand": brand,
        }
    )
    return False


def cart_line_total(line: Dict[str, Any]) -> float:
    p = line.get("price")
    q = int(line.get("qty", 0))
    if isinstance(p, (int, float)):
        return float(p) * q
    return 0.0


def cart_subtotal() -> float:
    _ensure_session()
    return sum(cart_line_total(l) for l in st.session_state.cart)


def record_scan(barcode: str, product: Dict[str, Any]) -> None:
    save_history(
        barcode=barcode,
        name=str(product.get("name", "Unknown Product")),
        price=str(product.get("price", "N/A")),
    )


def _invoice_for_current_cart() -> str:
    """
    One invoice number per distinct cart contents (avoids incrementing on every rerun).
    """
    _ensure_session()
    cart = st.session_state.cart
    if not cart:
        st.session_state.pop("inv_cart_fp", None)
        st.session_state.pop("invoice_number", None)
        return ""
    raw = json.dumps(cart, sort_keys=True)
    fp = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    if st.session_state.get("inv_cart_fp") != fp:
        st.session_state.inv_cart_fp = fp
        st.session_state.invoice_number = next_invoice_number()
    return str(st.session_state.get("invoice_number") or "")


# -----------------------------------------------------------------------------
# Tabs
# -----------------------------------------------------------------------------


def render_scan_tab(_settings: dict) -> None:
    st.header("Scan")
    st.markdown("Capture or upload a product image. One **best** EAN/UPC barcode is kept per scan.")
    st.divider()

    col_cfg, col_src = st.columns((1, 2))
    with col_cfg:
        use_yolo = st.checkbox("YOLO-assisted detection", value=False, key="s_yolo")
        preprocess_enabled = st.checkbox("Preprocessing", value=True, key="s_pre")
        yolo_model_path = st.text_input("YOLO weights path", value="yolov8n.pt", key="s_ym")
        use_api = st.checkbox("Use Open Food Facts when not in local DB", value=True, key="s_api")
        try_ocr = st.checkbox("OCR: printed price + expiry (pytesseract)", value=False, key="s_ocr")
        if try_ocr and not tesseract_available():
            st.warning("Install **pytesseract** and the **Tesseract** binary for OCR.")

    with col_src:
        uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"], key="s_up")
        cam = st.camera_input("Or use camera", key="s_cam")

    image_bgr = None
    try:
        if uploaded is not None:
            image_bgr = _uploaded_to_bgr(uploaded)
        elif cam is not None:
            image_bgr = _camera_to_bgr(cam)
    except Exception as exc:
        st.error(f"Image error: {exc}")
        return

    if image_bgr is None:
        st.info("Upload an image or use the camera.")
        return

    st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    if try_ocr and tesseract_available():
        ocr_price = try_read_price_from_region(image_bgr, None)
        exp = try_read_expiry_date(image_bgr, None)
        c1, c2 = st.columns(2)
        with c1:
            if ocr_price is not None:
                st.caption(f"OCR price hint: {_money(float(ocr_price))}")
        with c2:
            if exp is not None:
                if exp < date.today():
                    st.error(f"Expiry (OCR): {exp.isoformat()} — **possibly expired**")
                else:
                    st.success(f"Expiry (OCR): {exp.isoformat()}")

    config = DetectorConfig(
        use_yolo=use_yolo,
        preprocess_enabled=preprocess_enabled,
        yolo_model_path=yolo_model_path,
        debug=False,
    )
    result = detect_codes_from_image(image_bgr, config=config)
    detections = list(result.get("detections") or [])
    ann = cv2.cvtColor(result["annotated_image"], cv2.COLOR_BGR2RGB)
    st.subheader("Detection overlay")
    st.image(ann, use_container_width=True)

    if not detections:
        st.warning("No barcode detected.")
        return

    best = filter_valid_barcodes([d.get("value") for d in detections])
    if not best:
        st.error("Invalid barcode: no numeric EAN/UPC-like value (12–13 digits preferred).")
        return

    product = get_product_info(best, use_api=use_api)

    st.subheader("Product")
    st.markdown(
        f"| Field | Value |\n|------|------|\n"
        f"| Barcode | `{best}` |\n"
        f"| Name | {product.get('name')} |\n"
        f"| Price | {product.get('price')} |\n"
        f"| Brand | {product.get('brand')} |\n"
    )

    if st.button("Add to cart", type="primary", key="s_add"):
        merged = add_to_cart(product, best)
        record_scan(best, product)
        if merged:
            st.warning("Duplicate scan: quantity increased for this barcode.")
        else:
            st.success("Added to cart.")
        st.rerun()


def render_cart_tab() -> None:
    st.header("Cart")
    st.caption("Adjust quantities or remove lines. Structure: `{name, price, qty}` (+ barcode for merging).")
    st.divider()

    _ensure_session()
    cart = st.session_state.cart
    if not cart:
        st.info("Cart is empty — use **Scan**.")
        return

    for i, line in enumerate(list(cart)):
        p = line.get("price")
        qty = int(line.get("qty", 1))
        lt = cart_line_total(line)
        with st.container():
            c1, c2, c3, c4, c5 = st.columns((4, 1, 1, 1, 1))
            with c1:
                st.markdown(f"**{line.get('name')}**  \n`{line.get('barcode')}` · {line.get('brand')}")
            with c2:
                st.write(_money(p if isinstance(p, (int, float)) else None))
            with c3:
                if st.button("−", key=f"dq_{i}"):
                    cart[i]["qty"] = max(0, qty - 1)
                    if cart[i]["qty"] == 0:
                        cart.pop(i)
                    st.rerun()
            with c4:
                st.write(str(qty))
            with c5:
                if st.button("+", key=f"iq_{i}"):
                    cart[i]["qty"] = qty + 1
                    st.rerun()
            if st.button("Remove", key=f"rm_{i}"):
                cart.pop(i)
                st.rerun()
            st.divider()

    total_items = sum(int(x.get("qty", 0)) for x in cart)
    st.metric("Total line items (qty sum)", str(total_items))
    st.metric("Subtotal (₹)", f"{cart_subtotal():.2f}")

    if st.button("Empty cart", type="secondary"):
        st.session_state.cart = []
        st.rerun()


def render_billing_tab(settings: dict) -> None:
    st.header("Billing")
    st.markdown(f"**{settings['shop_name']}** · GST rate: **{settings['gst_rate'] * 100:.0f}%**")
    st.divider()

    _ensure_session()
    cart = st.session_state.cart
    gst_rate = float(settings["gst_rate"])
    subtotal = cart_subtotal()
    gst_amt = subtotal * gst_rate
    grand = subtotal + gst_amt

    rows = []
    for line in cart:
        p = line.get("price")
        q = int(line.get("qty", 0))
        lt = cart_line_total(line)
        rows.append(
            {
                "Product": line.get("name"),
                "Price": _money(p if isinstance(p, (int, float)) else None),
                "Quantity": q,
                "Total": f"{lt:.2f}" if isinstance(p, (int, float)) else "N/A",
                "price": p,
                "qty": q,
                "line_total": lt,
                "name": line.get("name"),
            }
        )

    if not rows:
        st.info("Cart is empty.")
        return

    st.dataframe(
        pd.DataFrame([{k: r[k] for k in ("Product", "Price", "Quantity", "Total")} for r in rows]),
        use_container_width=True,
        hide_index=True,
    )

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Total items", str(sum(int(x.get("qty", 0)) for x in cart)))
    with m2:
        st.metric("Subtotal (₹)", f"{subtotal:.2f}")
    with m3:
        st.metric("Grand total incl. GST (₹)", f"{grand:.2f}")

    st.caption(f"GST ({gst_rate * 100:.0f}%): ₹{gst_amt:.2f}")

    inv = _invoice_for_current_cart()
    st.caption(f"Invoice number for this cart: **{inv}**")

    pdf_lines = [
        {
            "name": r["name"],
            "price": r["price"],
            "qty": r["qty"],
            "line_total": r["line_total"],
        }
        for r in rows
    ]
    pdf_bytes = build_invoice_pdf_bytes(
        shop_name=settings["shop_name"],
        invoice_no=inv,
        lines=pdf_lines,
        subtotal=subtotal,
        gst_rate=gst_rate,
        gst_amount=gst_amt,
        grand_total=grand,
    )

    csv_bytes = cart_to_csv_bytes(
        [
            {
                "name": r["name"],
                "price": r["price"] if isinstance(r["price"], (int, float)) else "",
                "qty": r["qty"],
                "line_total": round(r["line_total"], 2),
            }
            for r in rows
        ]
    )

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download PDF receipt",
            data=pdf_bytes,
            file_name=f"{inv}.pdf",
            mime="application/pdf",
        )
    with d2:
        st.download_button(
            "Export CSV",
            data=csv_bytes,
            file_name=f"{inv}.csv",
            mime="text/csv",
        )


def render_dashboard_tab() -> None:
    st.header("Dashboard")
    st.markdown("Analytics from **scan history** stored in SQLite.")
    st.divider()

    stats = dashboard_stats()
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Total scans", f"{stats['total_scans']:,}")
    with m2:
        st.metric("Total revenue (parsed from history)", f"₹{stats['total_revenue']:.2f}")
    with m3:
        most = stats.get("most_scanned")
        if most:
            st.metric("Most scanned product", most["name"][:32], help=f"{most['barcode']} · {most['count']}×")
        else:
            st.metric("Most scanned product", "—")

    tp = pd.DataFrame(stats.get("top_products") or [])
    if tp.empty:
        st.info("No history yet — scan products in **Scan**.")
        return

    st.subheader("Product vs quantity")
    st.bar_chart(tp.set_index("product")["scans"])


def render_history_tab() -> None:
    st.header("History")
    st.divider()
    c1, c2, c3 = st.columns(3)
    with c1:
        start = st.date_input("From", value=None, key="h_a")
    with c2:
        end = st.date_input("To", value=None, key="h_b")
    with c3:
        q = st.text_input("Filter name / barcode", "", key="h_q")

    rows = get_history(
        start_date=start.isoformat() if start else None,
        end_date=end.isoformat() if end else None,
        product_query=q or None,
    )
    if not rows:
        st.info("No rows.")
        return
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_admin_tab() -> None:
    st.header("Admin")
    st.divider()

    with st.form("add_prod"):
        st.subheader("Add / update product")
        b = st.text_input("Barcode")
        n = st.text_input("Name")
        p = st.number_input("Price (₹)", min_value=0.0, format="%.2f")
        br = st.text_input("Brand")
        if st.form_submit_button("Save"):
            if not b.strip() or not n.strip():
                st.error("Barcode and name are required.")
            else:
                add_product(b.strip(), n.strip(), float(p), br.strip() or "Generic")
                st.success("Saved.")

    st.subheader("Catalog")
    prods = list_products()
    if not prods:
        st.caption("No products.")
        return
    st.dataframe(pd.DataFrame(prods), use_container_width=True, hide_index=True)

    opts = [p["barcode"] for p in prods]
    del_code = st.selectbox("Delete product", opts)
    if st.button("Delete selected", type="secondary"):
        delete_product(del_code)
        st.success("Deleted.")
        st.rerun()


def run_app() -> None:
    secrets = _get_secrets()
    settings = load_shop_settings(secrets)

    st.title("Smart Billing System")
    st.markdown(
        f"**{settings['shop_name']}** · Barcode POS with GST, receipts, and analytics."
    )
    st.divider()

    tabs = st.tabs(["Scan", "Cart", "Billing", "Dashboard", "History", "Admin"])
    with tabs[0]:
        render_scan_tab(settings)
    with tabs[1]:
        render_cart_tab()
    with tabs[2]:
        render_billing_tab(settings)
    with tabs[3]:
        render_dashboard_tab()
    with tabs[4]:
        render_history_tab()
    with tabs[5]:
        render_admin_tab()


if __name__ == "__main__":
    st.set_page_config(
        page_title="Smart Billing",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_db()
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.2rem; max-width: 1200px; }
        div[data-testid="stTabs"] button { font-weight: 600; }
        h1 { letter-spacing: -0.02em; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    _ensure_session()
    run_app()
