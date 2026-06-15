import cv2
import numpy as np

import re
from typing import Iterable, Optional, Sequence, Union


def is_decoder_ready() -> bool:
    """
    Return True when pyzbar and native ZBar backend are usable.
    """
    try:
        from pyzbar.pyzbar import decode

        # Force a real decode call so missing native ZBar is detected.
        decode(np.zeros((10, 10), dtype=np.uint8))
        return True
    except Exception:
        return False

# -------------------- ROTATION + PADDING --------------------

def _rotate(image, angle):
    if angle == 0:
        return image
    elif angle == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    elif angle == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    else:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)


def _add_padding(image, pad=40):
    return cv2.copyMakeBorder(
        image, pad, pad, pad, pad,
        cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )


# -------------------- ROI DETECTION --------------------

def _barcode_roi_candidates(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Improved edge detection (horizontal + vertical)
    sobel_x = cv2.Sobel(blur, cv2.CV_32F, 1, 0)
    sobel_y = cv2.Sobel(blur, cv2.CV_32F, 0, 1)

    sobel = cv2.addWeighted(
        cv2.convertScaleAbs(sobel_x), 0.7,
        cv2.convertScaleAbs(sobel_y), 0.3, 0
    )

    _, thresh = cv2.threshold(
        sobel, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Strong morphology
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 9))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    closed = cv2.dilate(closed, None, iterations=3)
    closed = cv2.erode(closed, None, iterations=1)

    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    rois = []
    h, w = gray.shape

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)

        # Relaxed filtering
        if bw < 30 or bh < 20:
            continue

        aspect_ratio = bw / float(max(1, bh))
        if aspect_ratio < 0.5 or aspect_ratio > 10:
            continue

        pad_x = int(0.1 * bw)
        pad_y = int(0.2 * bh)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + bw + pad_x)
        y2 = min(h, y + bh + pad_y)

        roi = image[y1:y2, x1:x2]

        if roi.size > 0:
            rois.append((roi, (x1, y1)))

    return rois


# -------------------- DECODERS --------------------

def _decode_barcode(image):
    if not hasattr(cv2, "barcode"):
        return []

    detector = cv2.barcode.BarcodeDetector()
    results = []

    try:
        ok, decoded_info, _, _ = detector.detectAndDecodeMulti(image)
        if decoded_info:
            for val in decoded_info:
                if val:
                    results.append(val)
    except:
        pass

    return results


def _decode_qr(image):
    detector = cv2.QRCodeDetector()
    data, _, _ = detector.detectAndDecode(image)
    return [data] if data else []


# -------------------- MAIN LOGIC --------------------

def filter_valid_barcodes(codes: Sequence[Union[str, dict]]) -> Optional[str]:
    """
    Pick ONE best barcode from noisy decodes.

    Rules:
    - numeric only
    - prefer length 13, then 12
    - otherwise keep the longest numeric
    - de-duplicate
    """
    values: list[str] = []
    for item in codes:
        if isinstance(item, dict):
            v = item.get("value")
        else:
            v = item
        if v is None:
            continue
        s = str(v).strip()
        if not s:
            continue
        if re.fullmatch(r"\d+", s):
            values.append(s)

    if not values:
        return None

    # De-dupe while preserving order
    seen = set()
    unique: list[str] = []
    for v in values:
        if v in seen:
            continue
        seen.add(v)
        unique.append(v)

    preferred = [v for v in unique if len(v) in (13, 12)]
    pool = preferred if preferred else unique

    # Prefer 13-digit over 12-digit (typical EAN13), then longest.
    pool.sort(key=lambda s: (len(s) == 13, len(s) == 12, len(s)), reverse=True)
    return pool[0]


def decode_codes(image, debug=False):
    all_results = set()

    angles = [0, 90, 180, 270]
    scales = [1.0, 2.0, 3.0]

    for angle in angles:
        rotated = _rotate(image, angle)
        padded = _add_padding(rotated)

        # Full image detection
        all_results.update(_decode_barcode(padded))
        all_results.update(_decode_qr(padded))

        # ROI detection
        rois = _barcode_roi_candidates(padded)

        for roi, _ in rois:
            for scale in scales:
                resized = cv2.resize(
                    roi, None,
                    fx=scale, fy=scale,
                    interpolation=cv2.INTER_CUBIC
                )

                for a in angles:
                    r = _rotate(resized, a)
                    r = _add_padding(r, 20)

                    all_results.update(_decode_barcode(r))
                    all_results.update(_decode_qr(r))

    return list(all_results)


# -------------------- COMPATIBILITY FIX --------------------

def decode_codes_multi_attempts(image, debug=False):
    """
    Keeps compatibility with your existing pipeline.
    """
    results = decode_codes(image, debug)
    best = filter_valid_barcodes(results)
    if not best:
        return []
    return [{"value": best, "type": "BARCODE", "bbox": [0, 0, 0, 0]}]


# -------------------- TEST FUNCTION --------------------

def detect_codes(image_path):
    img = cv2.imread(image_path)

    if img is None:
        print("❌ Image not loaded")
        return []

    print("[DEBUG] Image shape:", img.shape)

    results = decode_codes(img, debug=True)

    if not results:
        print("❌ No barcode detected")
    else:
        print("✅ Detected:", results)

    return results 