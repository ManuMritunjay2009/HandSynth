"""Tests for preprocessor.py using synthetic images."""

import numpy as np
import pytest

from handsynth.ingestion.preprocessor import (
    PreprocessingError,
    SegmentationError,
    extract_line_strips,
    preprocess_image,
)


def _make_synthetic_image(tmp_path, n_lines=3, width=1200, height=400):
    """Create a minimal synthetic sample image saved to disk."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for i in range(n_lines):
        y = int(height * (i + 0.5) / n_lines) - 8
        draw.text((40, y), "abcdef ghijkl mnopqr", fill=(10, 10, 10))
    path = tmp_path / "sample.jpg"
    img.save(str(path))
    return path


def test_preprocess_returns_binary(tmp_path):
    path = _make_synthetic_image(tmp_path)
    binary = preprocess_image(path)
    assert binary.ndim == 2
    unique_vals = np.unique(binary)
    assert set(unique_vals).issubset({0, 255})


def test_preprocess_rejects_blank_image(tmp_path):
    from PIL import Image
    img = Image.new("RGB", (400, 200), (255, 255, 255))
    path = tmp_path / "blank.jpg"
    img.save(str(path))
    with pytest.raises(PreprocessingError, match="bright"):
        preprocess_image(path)


def test_preprocess_rejects_all_black(tmp_path):
    from PIL import Image
    img = Image.new("RGB", (400, 200), (0, 0, 0))
    path = tmp_path / "black.jpg"
    img.save(str(path))
    with pytest.raises(PreprocessingError, match="dark"):
        preprocess_image(path)


def test_extract_line_strips_count(tmp_path):
    path = _make_synthetic_image(tmp_path, n_lines=3)
    binary = preprocess_image(path)
    strips = extract_line_strips(binary, n_lines=3)
    assert len(strips) == 3


def test_extract_strips_nonzero(tmp_path):
    path = _make_synthetic_image(tmp_path, n_lines=3)
    binary = preprocess_image(path)
    strips = extract_line_strips(binary, n_lines=3)
    for strip in strips:
        assert strip.max() > 0, "Each strip should contain ink pixels"
