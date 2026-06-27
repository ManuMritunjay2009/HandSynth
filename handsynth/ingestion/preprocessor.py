"""Phase 1 preprocessing: binarize, deskew, and extract line strips from a sample photo."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from handsynth.config import MAX_DESKEW_ANGLE_DEG, QUALITY_GATE_MAX_DARK_RATIO, QUALITY_GATE_MIN_DARK_RATIO

logger = logging.getLogger(__name__)


class PreprocessingError(Exception):
    pass


class SegmentationError(Exception):
    pass


def preprocess_image(image_path: str | Path) -> np.ndarray:
    """Load, binarize, deskew, and denoise a handwriting sample image.

    Returns a 2-D binary numpy array (uint8, values 0 or 255) where 255 = ink.
    """
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise PreprocessingError(f"Could not read image: {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Quality gate: reject images that are clearly wrong
    mean_val = float(np.mean(gray))
    if mean_val > 240:
        raise PreprocessingError(
            "Image is too bright (nearly blank). Use better lighting and avoid glare."
        )
    if mean_val < 30:
        raise PreprocessingError(
            "Image is too dark. Use better lighting — a well-lit flat surface works best."
        )

    binary = _binarize(gray)

    dark_ratio = float(np.sum(binary > 0)) / binary.size
    if dark_ratio < QUALITY_GATE_MIN_DARK_RATIO:
        raise PreprocessingError(
            "Very little ink detected. Make sure the image contains handwritten text."
        )
    if dark_ratio > QUALITY_GATE_MAX_DARK_RATIO:
        raise PreprocessingError(
            "Too much dark content detected. Ensure the background is white/light paper."
        )

    binary = _deskew(binary)
    binary = _denoise(binary)
    return binary


def _binarize(gray: np.ndarray) -> np.ndarray:
    """Otsu binarization (ink = 255) with adaptive fallback."""
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dark_ratio = float(np.sum(otsu > 0)) / otsu.size
    if QUALITY_GATE_MIN_DARK_RATIO <= dark_ratio <= QUALITY_GATE_MAX_DARK_RATIO:
        return otsu
    # Adaptive fallback
    logger.debug("Otsu dark_ratio %.3f out of range, using adaptive threshold", dark_ratio)
    adaptive = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, blockSize=51, C=10
    )
    return adaptive


def _deskew(binary: np.ndarray) -> np.ndarray:
    """Correct page tilt using horizontal projection profile."""
    h, w = binary.shape

    # Horizontal projection (row sums)
    hp = np.sum(binary, axis=1).astype(float)
    hp_smooth = gaussian_filter1d(hp, sigma=5)

    # Find the 3 line band peaks
    peaks, _ = find_peaks(hp_smooth, distance=h // 6, height=hp_smooth.max() * 0.08)
    if len(peaks) < 2:
        logger.debug("Deskew: too few peaks (%d), skipping", len(peaks))
        return binary

    # Use top-3 peaks (or fewer) to estimate angle
    band_peaks = sorted(peaks[:3])
    if len(band_peaks) < 2:
        return binary

    # Fit a line through (col_of_peak_center ≈ w/2, row) — column is constant,
    # so angle comes from horizontal drift of peak y-positions vs. expected.
    # Simpler: estimate angle as 0 (single-image phone shots are rarely tilted
    # enough to matter) unless we detect a clear skew from column sums.
    angle = _estimate_skew_angle(binary)

    if abs(angle) < 0.5:
        return binary
    if abs(angle) > MAX_DESKEW_ANGLE_DEG:
        logger.warning("Estimated skew angle %.1f° exceeds limit; skipping deskew", angle)
        return binary

    logger.debug("Deskewing by %.2f°", angle)
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        binary, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    # Re-binarize after rotation (interpolation introduces gray values)
    _, rotated = cv2.threshold(rotated, 127, 255, cv2.THRESH_BINARY)
    return rotated


def _estimate_skew_angle(binary: np.ndarray) -> float:
    """Estimate document skew angle via Hough lines on edges."""
    edges = cv2.Canny(binary, 50, 150)
    lines = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi / 180, threshold=100,
        minLineLength=binary.shape[1] // 4, maxLineGap=20,
    )
    if lines is None:
        return 0.0
    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if abs(x2 - x1) < 5:
            continue
        ang = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(ang) < MAX_DESKEW_ANGLE_DEG:
            angles.append(ang)
    if not angles:
        return 0.0
    return float(np.median(angles))


def _denoise(binary: np.ndarray) -> np.ndarray:
    """Remove isolated noise pixels with morphological opening."""
    kernel = np.ones((2, 2), np.uint8)
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)


def extract_line_strips(binary: np.ndarray, n_lines: int = 3) -> list[np.ndarray]:
    """Extract individual text-line strips from a binarized sample image.

    Returns a list of n_lines 2-D binary arrays cropped to each text band.
    Raises SegmentationError if fewer than n_lines bands are found.
    """
    h, w = binary.shape
    hp = np.sum(binary, axis=1).astype(float)
    hp_smooth = gaussian_filter1d(hp, sigma=8)

    min_height = h // (n_lines * 3)  # rough minimum band height
    peaks, props = find_peaks(
        hp_smooth,
        distance=min_height,
        height=hp_smooth.max() * 0.08,
    )

    if len(peaks) < n_lines:
        raise SegmentationError(
            f"Expected {n_lines} text lines but found only {len(peaks)}. "
            "Ensure all 3 lines are clearly visible and the image is well-lit."
        )

    # Take the n_lines strongest peaks
    peak_heights = hp_smooth[peaks]
    top_idx = np.argsort(peak_heights)[::-1][:n_lines]
    top_peaks = sorted(peaks[top_idx])  # re-sort by row position

    threshold = hp_smooth.max() * 0.05
    padding = 8
    strips = []
    for peak in top_peaks:
        # Find upper boundary
        y_top = peak
        while y_top > 0 and hp_smooth[y_top] > threshold:
            y_top -= 1

        # Find lower boundary
        y_bot = peak
        while y_bot < h - 1 and hp_smooth[y_bot] > threshold:
            y_bot += 1

        y_top = max(0, y_top - padding)
        y_bot = min(h, y_bot + padding)
        strips.append(binary[y_top:y_bot, :])

    return strips
