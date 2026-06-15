"""Performance comparison between pyzbar and optional YOLO-assisted detection."""

from __future__ import annotations

import os
import time
from typing import Dict, List

import cv2

from detector import DetectorConfig, detect_codes_from_image


def _collect_images(folder_path: str) -> List[str]:
    """Return image file paths from a directory."""
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
    return [
        os.path.join(folder_path, f)
        for f in sorted(os.listdir(folder_path))
        if f.lower().endswith(exts)
    ]


def _run_method(image_paths: List[str], config: DetectorConfig) -> Dict[str, float]:
    """Run detection over all images and collect time + detection count."""
    total_time = 0.0
    total_detections = 0
    processed_images = 0

    for path in image_paths:
        image = cv2.imread(path)
        if image is None:
            continue
        start = time.perf_counter()
        result = detect_codes_from_image(image, config=config)
        elapsed = time.perf_counter() - start
        total_time += elapsed
        total_detections += len(result["detections"])
        processed_images += 1

    avg_time = total_time / processed_images if processed_images else 0.0
    return {
        "images": processed_images,
        "total_time_sec": total_time,
        "avg_time_sec": avg_time,
        "detected_codes": float(total_detections),
    }


def compare_methods(
    folder_path: str,
    preprocess_enabled: bool = True,
    yolo_model_path: str = "models/barcode_qr_yolov8.pt",
) -> Dict[str, Dict[str, float]]:
    """Compare traditional pyzbar flow and YOLO-assisted flow on one image set."""
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    image_paths = _collect_images(folder_path)
    if not image_paths:
        raise ValueError(f"No images found in folder: {folder_path}")

    pyzbar_config = DetectorConfig(use_yolo=False, preprocess_enabled=preprocess_enabled)
    yolo_config = DetectorConfig(
        use_yolo=True,
        preprocess_enabled=preprocess_enabled,
        yolo_model_path=yolo_model_path,
    )

    pyzbar_metrics = _run_method(image_paths, pyzbar_config)
    yolo_metrics = _run_method(image_paths, yolo_config)

    comparison = {
        "traditional_pyzbar": pyzbar_metrics,
        "ai_yolo_assisted": yolo_metrics,
    }

    print("\nPerformance Comparison")
    print("-" * 60)
    for method, metrics in comparison.items():
        print(f"{method}:")
        print(f"  Images processed : {int(metrics['images'])}")
        print(f"  Total time (sec) : {metrics['total_time_sec']:.4f}")
        print(f"  Avg time/image   : {metrics['avg_time_sec']:.4f}")
        print(f"  Detected codes   : {int(metrics['detected_codes'])}")
    print("-" * 60)

    return comparison
