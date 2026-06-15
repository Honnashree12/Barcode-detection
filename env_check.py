"""Environment validation utilities for production readiness."""

from __future__ import annotations

import importlib
from typing import Dict


def _check_import(module_name: str) -> bool:
    """Return True when module can be imported."""
    try:
        importlib.import_module(module_name)
        return True
    except Exception:
        return False


def run_environment_check() -> Dict[str, bool]:
    """Run dependency checks including pyzbar backend availability."""
    from decoder import is_decoder_ready

    checks = {
        "opencv_python": _check_import("cv2"),
        "numpy": _check_import("numpy"),
        "pyzbar_python": _check_import("pyzbar"),
        "pyzbar_backend_zbar": is_decoder_ready(),
        "streamlit": _check_import("streamlit"),
        "ultralytics": _check_import("ultralytics"),
        "pandas": _check_import("pandas"),
        "reportlab": _check_import("reportlab"),
    }
    return checks


def print_environment_report() -> bool:
    """Print readiness report and return True if mandatory dependencies are available."""
    checks = run_environment_check()
    print("\nEnvironment Readiness Check")
    print("-" * 45)
    for name, ok in checks.items():
        status = "OK" if ok else "MISSING"
        print(f"{name:24} : {status}")
    print("-" * 45)

    mandatory_ok = (
        checks["opencv_python"]
        and checks["numpy"]
        and checks["pyzbar_python"]
        and checks["pyzbar_backend_zbar"]
        and checks["pandas"]
        and checks["reportlab"]
    )
    if not mandatory_ok:
        print(
            "Mandatory dependency issue detected. Install missing packages and ensure "
            "the native ZBar library is installed for pyzbar."
        )
    return mandatory_ok
