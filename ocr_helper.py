"""Optional OCR helpers for printed price tags (pytesseract)."""

from __future__ import annotations

from datetime import date
from typing import Optional, Tuple

import cv2
import numpy as np

_tesseract_checked = False
_tesseract_ok = False


def tesseract_available() -> bool:
    """Return True once if pytesseract + tesseract binary are usable."""
    global _tesseract_checked, _tesseract_ok
    if _tesseract_checked:
        return _tesseract_ok
    _tesseract_checked = True
    try:
        import pytesseract  # noqa: F401

        _tesseract_ok = True
    except Exception:
        _tesseract_ok = False
    return _tesseract_ok


def try_read_price_from_region(
    image_bgr: np.ndarray,
    bbox: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[float]:
    """
    Run light OCR on a grayscale crop to find a currency-like number.
    bbox: (x, y, w, h) in image coordinates; None = full image.
    """
    if image_bgr is None or image_bgr.size == 0:
        return None
    if not tesseract_available():
        return None

    import pytesseract
    import re

    h, w = image_bgr.shape[:2]
    if bbox:
        x, y, bw, bh = bbox
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w, x + bw), min(h, y + bh)
        crop = image_bgr[y1:y2, x1:x2]
    else:
        crop = image_bgr

    if crop.size == 0:
        return None

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    config = "--psm 6 -c tessedit_char_whitelist=0123456789.$"
    text = pytesseract.image_to_string(th, config=config) or ""
    matches = re.findall(r"\$?\s*(\d+(?:\.\d{1,2})?)", text)
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def try_read_expiry_date(
    image_bgr: np.ndarray,
    bbox: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[date]:
    """
    Best-effort expiry from printed text (DD/MM/YYYY, DD-MM-YYYY, MM/YY, EXP ...).
    Returns a date or None if not found / OCR unavailable.
    """
    if image_bgr is None or image_bgr.size == 0:
        return None
    if not tesseract_available():
        return None

    import pytesseract
    import re

    h, w = image_bgr.shape[:2]
    if bbox:
        x, y, bw, bh = bbox
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w, x + bw), min(h, y + bh)
        crop = image_bgr[y1:y2, x1:x2]
    else:
        crop = image_bgr

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    text = pytesseract.image_to_string(th, config="--psm 6") or ""

    patterns = [
        r"(?:EXP|Exp|EXPIRY|Expiry|USE BY|Best before)[:\s]*(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})",
        r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})",
        r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{2})\b",
    ]
    candidates: list[date] = []
    for pat in patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            g = m.groups()
            if len(g) >= 3:
                d, mo, y = int(g[0]), int(g[1]), int(g[2])
                if y < 100:
                    y += 2000
                try:
                    candidates.append(date(y, mo, d))
                except ValueError:
                    continue
    if not candidates:
        return None
    return max(candidates)
