"""Tests for preprocessing pipeline."""

import numpy as np

from preprocess import enhance_image


def test_preprocess_enabled_preserves_shape() -> None:
    image = np.zeros((100, 120, 3), dtype=np.uint8)
    out = enhance_image(image, enabled=True)
    assert out.shape == image.shape


def test_preprocess_disabled_returns_same_object() -> None:
    image = np.zeros((50, 60, 3), dtype=np.uint8)
    out = enhance_image(image, enabled=False)
    assert out is image
