"""CLI entry point for image, webcam, batch, and performance workflows."""

from __future__ import annotations

import argparse
import logging
import os
from typing import List

import cv2

from batch_processor import process_folder
from detector import DetectorConfig, detect_codes_from_image
from env_check import print_environment_report
from exporter import export_to_csv, export_to_pdf
from performance import compare_methods
from webcam import run_webcam_scanner
from webcam_scanner import run_webcam_scanner


def _print_detection_results(detections: List[dict]) -> None:
    """Print human-readable detection output to console."""
    if not detections:
        print("No barcode/QR code detected.")
        return

    print("Detected codes:")
    for idx, det in enumerate(detections, start=1):
        product = det.get("product", {})
        print(
            f"{idx}. [{det.get('type')}] {det.get('value')} | "
            f"Product: {product.get('name')} | Price: {product.get('price')} | Brand: {product.get('brand')}"
        )


def run_image_mode(
    image_path: str,
    output_dir: str,
    use_yolo: bool,
    preprocess_enabled: bool,
    yolo_model_path: str,
) -> None:
    """Detect codes from one image and save annotated + exported reports."""
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    os.makedirs(output_dir, exist_ok=True)
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")

    config = DetectorConfig(
        use_yolo=use_yolo,
        preprocess_enabled=preprocess_enabled,
        yolo_model_path=yolo_model_path,
        debug=True,
    )
    result = detect_codes_from_image(image, config=config)
    detections = result["detections"]
    _print_detection_results(detections)

    base_name = os.path.basename(image_path)
    annotated_path = os.path.join(output_dir, f"annotated_{base_name}")
    cv2.imwrite(annotated_path, result["annotated_image"])

    export_payload = [{"image_name": base_name, "detections": detections}]
    csv_path = export_to_csv(export_payload, os.path.join(output_dir, "single_result.csv"))
    pdf_path = export_to_pdf(export_payload, os.path.join(output_dir, "single_report.pdf"))

    print(f"Annotated image saved: {annotated_path}")
    print(f"CSV saved: {csv_path}")
    print(f"PDF saved: {pdf_path}")


def build_parser() -> argparse.ArgumentParser:
    """Build command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="AI-Powered Real-Time Barcode and QR Code Detection System with Product Information"
    )
    parser.add_argument(
        "--mode",
        choices=["image", "webcam", "batch", "performance"],
        default="image",
        help="Execution mode",
    )
    parser.add_argument("--image", default="images/sample_qr_like.jpg", help="Input image path for image mode")
    parser.add_argument("--folder", default="images", help="Input folder for batch/performance mode")
    parser.add_argument("--output", default="output", help="Output directory")
    parser.add_argument("--use-yolo", action="store_true", help="Enable YOLOv8-assisted detection")
    parser.add_argument("--no-preprocess", action="store_true", help="Disable image preprocessing")
    parser.add_argument(
        "--yolo-model",
        default="models/barcode_qr_yolov8.pt",
        help="Path to YOLO model file for barcode/QR region detection",
    )
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="Run environment readiness check and exit",
    )
    return parser


def main() -> None:
    """Program entry function for all modes."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args()
    preprocess_enabled = not args.no_preprocess

    if args.check_env:
        ready = print_environment_report()
        if not ready:
            raise SystemExit(1)
        raise SystemExit(0)

    if args.mode == "image":
        run_image_mode(args.image, args.output, args.use_yolo, preprocess_enabled, args.yolo_model)
    elif args.mode == "webcam":
        run_webcam_scanner(
            use_yolo=args.use_yolo,
            preprocess_enabled=preprocess_enabled,
            yolo_model_path=args.yolo_model,
        )
    elif args.mode == "batch":
        results = process_folder(
            folder_path=args.folder,
            output_dir=args.output,
            use_yolo=args.use_yolo,
            preprocess_enabled=preprocess_enabled,
            yolo_model_path=args.yolo_model,
        )
        print(f"Batch complete. Processed {len(results)} images. Outputs in: {args.output}")
    elif args.mode == "performance":
        compare_methods(args.folder, preprocess_enabled=preprocess_enabled, yolo_model_path=args.yolo_model)
    else:
        parser.error("Unsupported mode selected.")


if __name__ == "__main__":
    main()
