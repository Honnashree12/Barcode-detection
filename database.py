"""SQLite persistence for products, scan history, and billing analytics."""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Resolved path next to this package so Streamlit cwd does not matter.
DB_PATH = Path(__file__).resolve().parent / "products.db"


def get_connection() -> sqlite3.Connection:
    """Return a new database connection (caller should close)."""
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _parse_money_to_float(value: Any) -> Optional[float]:
    """Best-effort parse of price strings like '$1.99', '14', 'N/A'."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s or s.upper() == "N/A":
        return None
    cleaned = re.sub(r"[^\d.\-]", "", s)
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def init_db() -> None:
    """Create tables and seed demo products once (idempotent)."""
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS products (
                barcode TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                price REAL,
                brand TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                barcode TEXT NOT NULL,
                name TEXT NOT NULL,
                price TEXT NOT NULL,
                date_time TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        conn.commit()

        cur.execute("SELECT COUNT(*) AS c FROM products")
        count = int(cur.fetchone()["c"])
        if count == 0:
            _seed_initial_products(conn)
    finally:
        conn.close()


def _seed_initial_products(conn: sqlite3.Connection) -> None:
    """Populate products from mock DB and legacy inline catalog (first run only)."""
    rows: List[Tuple[str, str, Optional[float], str]] = []

    try:
        from product_db import PRODUCT_DB

        for code, info in PRODUCT_DB.items():
            rows.append(
                (
                    str(code).strip(),
                    str(info.get("name", "Product")),
                    _parse_money_to_float(info.get("price")),
                    str(info.get("brand", "Generic")),
                )
            )
    except Exception:
        pass

    # Legacy SKUs previously embedded in product_lookup.py (keeps old demos working).
    legacy = {
        "8901058850013": ("Maggi 2-Minute Noodles", 14.0, "Nestle"),
        "90714122": ("Maggi Noodles Pack", 14.0, "Nestle"),
        "8901491101837": ("Dairy Milk Chocolate", 50.0, "Cadbury"),
        "7622201440176": ("Dairy Milk Chocolate", 50.0, "Cadbury"),
        "22815101": ("Dairy Milk Small Pack", 20.0, "Cadbury"),
        "8901719255144": ("Parle-G Biscuits", 10.0, "Parle"),
        " 8901719255144": ("Parle-G Biscuits", 10.0, "Parle"),
    }
    for barcode, (name, price, brand) in legacy.items():
        rows.append((barcode.strip(), name, price, brand))

    cur = conn.cursor()
    for barcode, name, price, brand in rows:
        cur.execute(
            """
            INSERT OR IGNORE INTO products (barcode, name, price, brand)
            VALUES (?, ?, ?, ?)
            """,
            (barcode, name, price, brand),
        )
    conn.commit()


def add_product(barcode: str, name: str, price: float, brand: str) -> None:
    """Insert or replace a product row."""
    barcode = str(barcode).strip()
    if not barcode:
        raise ValueError("barcode is required")
    conn = get_connection()
    try:
        conn.execute(
            """
            INSERT INTO products (barcode, name, price, brand)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(barcode) DO UPDATE SET
                name=excluded.name,
                price=excluded.price,
                brand=excluded.brand
            """,
            (barcode, name, float(price), brand.strip()),
        )
        conn.commit()
    finally:
        conn.close()


def get_product(barcode: str) -> Optional[Dict[str, Any]]:
    """Return one product dict or None if missing."""
    barcode = str(barcode).strip() if barcode else ""
    if not barcode:
        return None
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT barcode, name, price, brand FROM products WHERE barcode = ?",
            (barcode,),
        ).fetchone()
        if row is None:
            row = conn.execute(
                "SELECT barcode, name, price, brand FROM products WHERE barcode LIKE ?",
                (f"%{barcode}%",),
            ).fetchone()
        if row is None:
            return None
        return {
            "barcode": row["barcode"],
            "name": row["name"],
            "price": row["price"],
            "brand": row["brand"],
        }
    finally:
        conn.close()


def save_history(barcode: str, name: str, price: str) -> None:
    """Persist a single scan event."""
    conn = get_connection()
    try:
        conn.execute(
            """
            INSERT INTO history (barcode, name, price, date_time)
            VALUES (?, ?, ?, ?)
            """,
            (
                str(barcode).strip(),
                str(name),
                str(price),
                datetime.now().isoformat(timespec="seconds"),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def get_history(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    product_query: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Return scan history rows newest-first.
    start_date / end_date: ISO date 'YYYY-MM-DD' compared against date(date_time).
    product_query: case-insensitive substring on name or barcode.
    """
    conn = get_connection()
    try:
        sql = "SELECT id, barcode, name, price, date_time FROM history WHERE 1=1"
        params: List[Any] = []
        if start_date:
            sql += " AND date(date_time) >= date(?)"
            params.append(start_date)
        if end_date:
            sql += " AND date(date_time) <= date(?)"
            params.append(end_date)
        if product_query and product_query.strip():
            q = f"%{product_query.strip()}%"
            sql += " AND (name LIKE ? OR barcode LIKE ?)"
            params.extend([q, q])
        sql += " ORDER BY date_time DESC, id DESC"
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def meta_get(key: str, default: str = "") -> str:
    conn = get_connection()
    try:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        if row is None:
            return default
        return str(row["value"])
    finally:
        conn.close()


def meta_set(key: str, value: str) -> None:
    conn = get_connection()
    try:
        conn.execute(
            """
            INSERT INTO meta (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )
        conn.commit()
    finally:
        conn.close()


def next_invoice_number() -> str:
    """Monotonic invoice id for receipts (persisted in meta)."""
    try:
        n = int(meta_get("invoice_counter", "0"))
    except ValueError:
        n = 0
    n += 1
    meta_set("invoice_counter", str(n))
    return f"INV-{n:06d}"


def list_products() -> List[Dict[str, Any]]:
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT barcode, name, price, brand FROM products ORDER BY name"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def delete_product(barcode: str) -> None:
    code = str(barcode).strip()
    if not code:
        raise ValueError("barcode required")
    conn = get_connection()
    try:
        conn.execute("DELETE FROM products WHERE barcode = ?", (code,))
        conn.commit()
    finally:
        conn.close()


def dashboard_stats() -> Dict[str, Any]:
    """Aggregate metrics for the dashboard tab."""
    conn = get_connection()
    try:
        total_scans = int(conn.execute("SELECT COUNT(*) AS c FROM history").fetchone()["c"])

        top = conn.execute(
            """
            SELECT barcode, name, COUNT(*) AS cnt
            FROM history
            GROUP BY barcode, name
            ORDER BY cnt DESC
            LIMIT 1
            """
        ).fetchone()

        most = None
        if top:
            most = {"barcode": top["barcode"], "name": top["name"], "count": int(top["cnt"])}

        rows = conn.execute("SELECT price FROM history").fetchall()
        revenue = 0.0
        for r in rows:
            v = _parse_money_to_float(r["price"])
            if v is not None:
                revenue += v

        daily = conn.execute(
            """
            SELECT date(date_time) AS d, COUNT(*) AS cnt
            FROM history
            GROUP BY date(date_time)
            ORDER BY d
            """
        ).fetchall()

        by_product = conn.execute(
            """
            SELECT name, COUNT(*) AS cnt
            FROM history
            GROUP BY name
            ORDER BY cnt DESC
            LIMIT 8
            """
        ).fetchall()

        return {
            "total_scans": total_scans,
            "most_scanned": most,
            "total_revenue": revenue,
            "daily_counts": [{"date": r["d"], "scans": int(r["cnt"])} for r in daily],
            "top_products": [{"product": r["name"], "scans": int(r["cnt"])} for r in by_product],
        }
    finally:
        conn.close()
