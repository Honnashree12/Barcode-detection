"""Image preprocessing utilities for barcode and QR detection."""

from __future__ import annotations

import cv2
import numpy as np


def enhance_image(image: np.ndarray, enabled: bool = True) -> np.ndarray:
    """Apply optional preprocessing pipeline to improve code readability."""
    if image is None:
        raise ValueError("Input image is None.")
    if not enabled:
        return image

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    equalized = cv2.equalizeHist(gray)
    blurred = cv2.GaussianBlur(equalized, (5, 5), 0)
    thresholded = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2,
    )
    return cv2.cvtColor(thresholded, cv2.COLOR_GRAY2BGR)
