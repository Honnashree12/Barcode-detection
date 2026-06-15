"""Real-time webcam scanning module."""

from __future__ import annotations

import cv2

from detector import DetectorConfig, detect_codes_from_image


def run_webcam_scanner(
    use_yolo: bool = False,
    preprocess_enabled: bool = True,
    yolo_model_path: str = "models/barcode_qr_yolov8.pt",
) -> None:
    """Start webcam loop and scan barcode/QR frames until ESC is pressed."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Unable to open webcam. Check camera permissions and device availability.")

    config = DetectorConfig(
        use_yolo=use_yolo,
        preprocess_enabled=preprocess_enabled,
        yolo_model_path=yolo_model_path,
    )

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to read frame from webcam.")
                break

            result = detect_codes_from_image(frame, config=config)
            annotated = result["annotated_image"]

            cv2.putText(
                annotated,
                "Press ESC to exit",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("AI Barcode/QR Scanner", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
