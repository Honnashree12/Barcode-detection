# AI-Powered Real-Time Barcode and QR Code Detection System with Product Information

Production-ready Python project for detecting barcodes and QR codes from images, webcam streams, and batch folders, with product lookup, exports, and optional YOLOv8-assisted region detection.

## Features

- Image-based detection using OpenCV + pyzbar
- Real-time webcam scanning (press `ESC` to close)
- Optional YOLOv8-assisted barcode/QR region proposal (`ultralytics`)
- Product information lookup from mock database
- Streamlit web app for interactive image upload and detection
- Batch folder processing with annotated image output
- Performance comparison between pyzbar and YOLO-assisted modes
- Image preprocessing pipeline (grayscale, equalization, blur, threshold)
- Export results to CSV and PDF reports
- Unified barcode + QR processing pipeline

## Project Structure

```text
barcode_project/
│
├── main.py
├── detector.py
├── decoder.py
├── webcam.py
├── preprocess.py
├── product_db.py
├── batch_processor.py
├── performance.py
├── exporter.py
├── app.py
├── requirements.txt
├── README.md
├── images/
└── output/
```

## Technologies Used

- Python 3.10+
- OpenCV (`cv2`)
- pyzbar
- ultralytics (YOLOv8)
- numpy
- pandas
- streamlit
- reportlab
- matplotlib

## Installation

1. Create and activate a Python virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. (Windows + pyzbar only) Install native ZBar backend:
   - Recommended: install `zbar` through your package manager or downloadable binaries.
   - `pyzbar` requires native ZBar to actually decode barcodes/QR.

4. Validate your setup:

```bash
python main.py --check-env
```

## Run the Project

### 1) CLI Entry Point

```bash
python main.py --mode image --image images/sample_qr_like.jpg
```

Other modes:

```bash
python main.py --mode webcam
python main.py --mode batch --folder images --output output
python main.py --mode performance --folder images
```

Optional flags:

- `--use-yolo` to enable YOLOv8-assisted region detection
- `--no-preprocess` to disable preprocessing
- `--yolo-model` to point to your custom barcode/QR YOLO model file

### 2) Streamlit App

```bash
streamlit run app.py
```

## Output Files

- Annotated images are saved in `output/`
- CSV exports:
  - `output/single_result.csv` for image mode
  - `output/batch_results.csv` for batch mode
- PDF reports:
  - `output/single_report.pdf` for image mode
  - `output/batch_report.pdf` for batch mode

## Notes on YOLO

- YOLO support is optional by design.
- The pipeline uses YOLO to propose candidate regions, then decodes them with pyzbar.
- If YOLO is unavailable or fails at runtime, the system automatically falls back to pyzbar full-image decoding.
- For best results, use a barcode/QR-specific trained YOLOv8 model and pass it with `--yolo-model`.
- Default expected path is `models/barcode_qr_yolov8.pt` (you can change it from CLI or Streamlit UI).

## Sample Images

This repository includes sample images in `images/` to verify pipeline wiring quickly.
For realistic detection results, replace/add images containing real barcodes and QR codes.

## Test Suite

Run automated tests:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q
```

On PowerShell:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD=1; pytest -q
```

These tests validate core utility behavior (preprocessing, product lookup, export flattening).
