"""Normalizes character crops to a standard 64px-tall RGBA PNG and computes profile metrics."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from handsynth.config import EXIT_ZONE_MAP, TARGET_CHAR_HEIGHT

logger = logging.getLogger(__name__)


@dataclass
class CharAsset:
    char: str
    sample_idx: int
    image_path: str           # relative to profile root
    width_px: int
    height_px: int
    baseline_y: int           # row of the baseline within this glyph image
    exit_zone: str
    entry_zone: str           # simplified: same as exit_zone for now


@dataclass
class ProfileMetrics:
    avg_char_height_px: float
    avg_char_width_px: float
    avg_word_gap_px: float
    avg_line_height_px: float   # baseline-to-baseline between line strips
    slant_angle_deg: float
    stroke_width_avg_px: float
    baseline_y_fraction: float  # baseline_y / TARGET_CHAR_HEIGHT
    ink_color_rgb: tuple[int, int, int]


def normalize_char(
    char_crop: np.ndarray,
    full_strip: np.ndarray,
    char_label: str,
    sample_idx: int,
    output_path: Path,
) -> CharAsset:
    """Normalize a character crop and save it as a 64px-tall RGBA PNG.

    char_crop   — binary 2-D array of just this character (ink=255)
    full_strip  — the full line strip from which this crop was taken
    char_label  — the expected character (e.g. 'a', 'T', '3')
    sample_idx  — which sample image (0, 1, 2) this came from
    output_path — where to save the RGBA PNG
    """
    # 1. Tight crop: bounding box of ink pixels + 2px padding
    rows = np.any(char_crop > 0, axis=1)
    cols = np.any(char_crop > 0, axis=0)
    if not rows.any() or not cols.any():
        logger.warning("Empty crop for '%s' sample %d; using full crop", char_label, sample_idx)
        tight = char_crop
    else:
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        pad = 2
        rmin = max(0, rmin - pad)
        rmax = min(char_crop.shape[0] - 1, rmax + pad)
        cmin = max(0, cmin - pad)
        cmax = min(char_crop.shape[1] - 1, cmax + pad)
        tight = char_crop[rmin : rmax + 1, cmin : cmax + 1]

    crop_h, crop_w = tight.shape

    # 2. Scale to TARGET_CHAR_HEIGHT
    scale = TARGET_CHAR_HEIGHT / max(crop_h, 1)
    new_w = max(1, int(crop_w * scale))
    resized = cv2.resize(tight, (new_w, TARGET_CHAR_HEIGHT), interpolation=cv2.INTER_AREA)

    # 3. Background removal → RGBA
    # Re-binarize after resize interpolation
    _, mask = cv2.threshold(resized, 127, 255, cv2.THRESH_BINARY)
    # Soft edges for natural compositing
    mask_soft = cv2.GaussianBlur(mask, (3, 3), 1)

    # Build RGBA: ink pixels in black (ink color applied at synthesis time via tint)
    rgba = np.zeros((TARGET_CHAR_HEIGHT, new_w, 4), dtype=np.uint8)
    rgba[:, :, 3] = mask_soft  # alpha = ink presence

    # 4. Detect baseline position within this glyph
    baseline_y_in_strip = _detect_baseline(full_strip)
    strip_h = full_strip.shape[0]
    # Project the strip baseline into the normalized glyph coordinate
    # We need to know where the tight crop started within the strip
    # We pass only the crop, so we approximate: assume baseline is at ~70% of height
    # (overridden if strip baseline is within the crop region)
    if crop_h > 0:
        baseline_frac = baseline_y_in_strip / max(strip_h, 1)
        baseline_y_norm = int(np.clip(baseline_frac * TARGET_CHAR_HEIGHT, 0, TARGET_CHAR_HEIGHT - 1))
    else:
        baseline_y_norm = int(TARGET_CHAR_HEIGHT * 0.73)

    # 5. Save RGBA PNG
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pil_rgba = Image.fromarray(rgba, "RGBA")
    pil_rgba.save(str(output_path))

    exit_zone = EXIT_ZONE_MAP.get(char_label, "baseline")

    return CharAsset(
        char=char_label,
        sample_idx=sample_idx,
        image_path=str(output_path),
        width_px=new_w,
        height_px=TARGET_CHAR_HEIGHT,
        baseline_y=baseline_y_norm,
        exit_zone=exit_zone,
        entry_zone="baseline",  # simplified; refined later
    )


def _detect_baseline(strip: np.ndarray) -> int:
    """Find the baseline row in a full line strip (row with max ink density in lower half)."""
    h = strip.shape[0]
    hp = np.sum(strip, axis=1).astype(float)
    lower_half = hp[h // 2 :]
    if lower_half.max() == 0:
        return int(h * 0.73)
    local_max = int(np.argmax(lower_half)) + h // 2
    return local_max


def extract_metrics(
    line_strips: list[np.ndarray],
    char_assets_per_strip: list[list[CharAsset]],
) -> ProfileMetrics:
    """Compute aggregate profile metrics from extracted strips and char assets."""
    all_widths: list[float] = []
    all_heights: list[float] = []
    slant_angles: list[float] = []

    for assets in char_assets_per_strip:
        for asset in assets:
            all_widths.append(asset.width_px)
            all_heights.append(asset.height_px)

    avg_char_width = float(np.mean(all_widths)) if all_widths else 38.0
    avg_char_height = float(np.mean(all_heights)) if all_heights else TARGET_CHAR_HEIGHT

    # Word gap: average gap between words — estimated as ~60% of avg char width
    avg_word_gap = avg_char_width * 0.6

    # Line height: baseline-to-baseline between strip centers
    if len(line_strips) >= 2:
        strip_centers = [
            _detect_baseline(s) + sum(s2.shape[0] for s2 in line_strips[:i])
            for i, s in enumerate(line_strips)
        ]
        gaps = [strip_centers[i + 1] - strip_centers[i] for i in range(len(strip_centers) - 1)]
        avg_line_height = float(np.mean(gaps)) if gaps else avg_char_height * 1.5
    else:
        avg_line_height = avg_char_height * 1.5

    # Slant angle from image moments of the first strip
    slant = _estimate_slant(line_strips[0]) if line_strips else 0.0

    # Stroke width: skeleton-based approximation on first strip
    stroke_w = _estimate_stroke_width(line_strips[0]) if line_strips else 3.0

    # Ink color: darkest pixels in the first strip (treated as representative)
    ink_rgb = _estimate_ink_color(line_strips[0]) if line_strips else (20, 20, 20)

    # Baseline fraction: average across strip baseline detections
    baseline_fracs = [_detect_baseline(s) / max(s.shape[0], 1) for s in line_strips]
    baseline_frac = float(np.mean(baseline_fracs)) if baseline_fracs else 0.73

    return ProfileMetrics(
        avg_char_height_px=avg_char_height,
        avg_char_width_px=avg_char_width,
        avg_word_gap_px=avg_word_gap,
        avg_line_height_px=avg_line_height,
        slant_angle_deg=slant,
        stroke_width_avg_px=stroke_w,
        baseline_y_fraction=baseline_frac,
        ink_color_rgb=ink_rgb,
    )


def _estimate_slant(strip: np.ndarray) -> float:
    moments = cv2.moments(strip)
    mu11 = moments.get("mu11", 0.0)
    mu20 = moments.get("mu20", 1.0)
    if abs(mu20) < 1e-6:
        return 0.0
    return float(np.degrees(np.arctan2(mu11, mu20)))


def _estimate_stroke_width(strip: np.ndarray) -> float:
    """Estimate average stroke width via distance transform."""
    if strip.max() == 0:
        return 3.0
    dist = cv2.distanceTransform(strip, cv2.DIST_L2, 5)
    # Stroke width ≈ 2 × mean of local maxima in distance transform
    nonzero = dist[dist > 0]
    if len(nonzero) == 0:
        return 3.0
    return float(np.mean(nonzero)) * 2.0


def _estimate_ink_color(strip: np.ndarray) -> tuple[int, int, int]:
    """Return a representative dark ink RGB colour from the binarized strip.

    Since the strip is already binary, we return default ink colour here.
    The actual ink colour is extracted from the original colour image by
    profile_builder, which has access to the raw BGR image.
    """
    return (20, 20, 20)
