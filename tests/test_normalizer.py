"""Tests for normalizer.py."""

import numpy as np
import pytest
from PIL import Image

from handsynth.config import TARGET_CHAR_HEIGHT
from handsynth.ingestion.normalizer import normalize_char


def _make_char_crop(h: int = 50, w: int = 30) -> np.ndarray:
    """Simple filled rectangle simulating a character crop."""
    crop = np.zeros((h, w), dtype=np.uint8)
    crop[5:h - 5, 3:w - 3] = 255
    return crop


def _make_strip(h: int = 60, w: int = 300) -> np.ndarray:
    strip = np.zeros((h, w), dtype=np.uint8)
    strip[15:50, :] = 200  # simulate x-height region with ink
    return strip


def test_output_height_is_target(tmp_path):
    crop = _make_char_crop()
    strip = _make_strip()
    out = tmp_path / "a_0.png"
    asset = normalize_char(crop, strip, "a", 0, out)
    assert asset.height_px == TARGET_CHAR_HEIGHT


def test_output_file_exists(tmp_path):
    crop = _make_char_crop()
    strip = _make_strip()
    out = tmp_path / "b_0.png"
    normalize_char(crop, strip, "b", 0, out)
    assert out.exists()


def test_output_is_rgba(tmp_path):
    crop = _make_char_crop()
    strip = _make_strip()
    out = tmp_path / "c_0.png"
    normalize_char(crop, strip, "c", 0, out)
    img = Image.open(str(out))
    assert img.mode == "RGBA"


def test_alpha_channel_has_ink(tmp_path):
    crop = _make_char_crop()
    strip = _make_strip()
    out = tmp_path / "d_0.png"
    normalize_char(crop, strip, "d", 0, out)
    img = Image.open(str(out))
    alpha = np.array(img)[:, :, 3]
    assert alpha.max() > 0, "Alpha channel should have non-zero values (ink present)"


def test_baseline_y_in_bounds(tmp_path):
    crop = _make_char_crop()
    strip = _make_strip()
    out = tmp_path / "e_0.png"
    asset = normalize_char(crop, strip, "e", 0, out)
    assert 0 <= asset.baseline_y < TARGET_CHAR_HEIGHT


def test_exit_zone_assigned(tmp_path):
    crop = _make_char_crop()
    strip = _make_strip()
    out = tmp_path / "o_0.png"
    asset = normalize_char(crop, strip, "o", 0, out)
    assert asset.exit_zone == "top"   # 'o' is a top-exit letter

    out2 = tmp_path / "g_0.png"
    asset2 = normalize_char(crop, strip, "g", 0, out2)
    assert asset2.exit_zone == "descender"
