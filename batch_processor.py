"""Batch processing module for folder-based image scanning."""

from __future__ import annotations

import os
from typing import Dict, List
import cv2

from detector import DetectorConfig, detect_codes_from_image
from exporter import export_to_csv, export_to_pdf


SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def process_folder(
    folder_path: str,
    output_dir: str = "output",
    use_yolo: bool = False,
    preprocess_enabled: bool = True,
    yolo_model_path: str = "models/barcode_qr_yolov8.pt",
) -> List[Dict]:
    """Process all images in a folder and export consolidated CSV/PDF results."""
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"Input folder not found: {folder_path}")

    os.makedirs(output_dir, exist_ok=True)
    config = DetectorConfig(
        use_yolo=use_yolo,
        preprocess_enabled=preprocess_enabled,
        yolo_model_path=yolo_model_path,
    )
    all_results: List[Dict] = []

    image_files = [f for f in sorted(os.listdir(folder_path)) if f.lower().endswith(SUPPORTED_EXTENSIONS)]
    for file_name in image_files:
        image_path = os.path.join(folder_path, file_name)
        image = cv2.imread(image_path)
        if image is None:
            print(f"Skipping unreadable image: {image_path}")
            continue

        result = detect_codes_from_image(image, config=config)
        annotated_name = f"annotated_{file_name}"
        annotated_path = os.path.join(output_dir, annotated_name)
        cv2.imwrite(annotated_path, result["annotated_image"])

        all_results.append({"image_name": file_name, "detections": result["detections"]})

    csv_path = os.path.join(output_dir, "batch_results.csv")
    pdf_path = os.path.join(output_dir, "batch_report.pdf")
    export_to_csv(all_results, csv_path)
    export_to_pdf(all_results, pdf_path)
    return all_results
