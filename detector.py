"""Detection module combining pyzbar and optional YOLOv8 region proposal."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from decoder import decode_codes, decode_codes_multi_attempts
logger = logging.getLogger(__name__)

from preprocess import enhance_image
from product_lookup import get_product_info

try:
    from ultralytics import YOLO
except Exception:  # pragma: no cover - gracefully handles missing dependency at runtime
    YOLO = None


@dataclass
class DetectorConfig:
    """Runtime configuration for code detection."""

    use_yolo: bool = False
    yolo_model_path: str = "models/barcode_qr_yolov8.pt"
    preprocess_enabled: bool = True
    conf_threshold: float = 0.25
    debug: bool = False


def _clip_bbox(x1: int, y1: int, x2: int, y2: int, width: int, height: int) -> Tuple[int, int, int, int]:
    """Clip bounding box coordinates to valid image bounds."""
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))
    return x1, y1, x2, y2


def _decode_with_yolo_regions(
    image: np.ndarray,
    model: "YOLO",
    conf_threshold: float,
) -> List[Dict]:
    """Run YOLO and decode pyzbar inside each detected region."""
    h, w = image.shape[:2]
    detections: List[Dict] = []
    seen_keys = set()

    yolo_results = model.predict(image, conf=conf_threshold, verbose=False)
    for result in yolo_results:
        if result.boxes is None:
            continue
        for box in result.boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = map(int, box)
            x1, y1, x2, y2 = _clip_bbox(x1, y1, x2, y2, w, h)
            if x2 <= x1 or y2 <= y1:
                continue
            roi = image[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            decoded_roi = decode_codes(roi)
            for item in decoded_roi:
                bx, by, bw, bh = item["bbox"]
                abs_bbox = [x1 + bx, y1 + by, bw, bh]
                key = (item["value"], item["type"], tuple(abs_bbox))
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                detections.append(
                    {
                        "value": item["value"],
                        "type": item["type"],
                        "bbox": abs_bbox,
                    }
                )

    return detections


def draw_detections(image: np.ndarray, detections: List[Dict]) -> np.ndarray:
    """Draw bounding boxes and labels with optional product info."""
    annotated = image.copy()
    for det in detections:
        x, y, w, h = det["bbox"]
        value = det["value"]
        code_type = det["type"]
        product = det.get("product", {})
        label = f"{code_type}: {value}"
        if product:
            label += f" | {product.get('name', 'Unknown')}"

        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            annotated,
            label[:120],
            (x, max(20, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    return annotated


def detect_codes_from_image(
    image: np.ndarray,
    config: Optional[DetectorConfig] = None,
) -> Dict:
    """Detect and decode barcode/QR from an image using optional YOLO fallback."""
    if image is None:
        raise ValueError("Input image is None.")

    cfg = config or DetectorConfig()
    processed = enhance_image(image, enabled=cfg.preprocess_enabled)
    yolo_used = False
    detections: List[Dict] = []

    if cfg.use_yolo and YOLO is not None:
        try:
            model_path = cfg.yolo_model_path
            if not os.path.exists(model_path):
                logger.warning("YOLO model not found at '%s'. Falling back to pyzbar.", model_path)
            else:
                model = YOLO(model_path)
                detections = _decode_with_yolo_regions(processed, model, cfg.conf_threshold)
                yolo_used = True
        except Exception as exc:
            logger.warning("YOLO detection failed, falling back to pyzbar. Error: %s", exc)
            detections = []
            yolo_used = False
    elif cfg.use_yolo and YOLO is None:
        logger.warning("ultralytics is not installed. Falling back to pyzbar.")

    # pyzbar decode: must use the ORIGINAL image (not heavily preprocessed).
    if not detections:
        detections = decode_codes_multi_attempts(image, debug=cfg.debug)

    for det in detections:
        det["product"] = get_product_info(det["value"])

    annotated = draw_detections(image, detections)
    return {
        "detections": detections,
        "annotated_image": annotated,
        "used_yolo": yolo_used,
    }
