"""Background line detection and text word-wrapping for synthesis."""

from __future__ import annotations

import logging

import cv2
import numpy as np
from PIL import Image

from handsynth.synthesis.profile_loader import UserProfile

logger = logging.getLogger(__name__)


def detect_ruled_lines(bg_image: Image.Image) -> list[int]:
    """Detect horizontal ruled line y-positions from a background image.

    Returns a sorted list of y-pixel positions (one per ruled line).
    Falls back to synthetic evenly-spaced lines if none are detected.
    """
    gray = np.array(bg_image.convert("L"))
    h, w = gray.shape

    edges = cv2.Canny(gray, 30, 100)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=max(100, w // 8),
        minLineLength=int(w * 0.55),
        maxLineGap=30,
    )

    y_positions: list[int] = []
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if abs(y1 - y2) <= 5:  # nearly horizontal
                y_positions.append((y1 + y2) // 2)

    # Cluster y-values within 5px tolerance
    y_positions = _cluster_lines(y_positions, tolerance=5)

    if len(y_positions) < 3:
        logger.info("Fewer than 3 ruled lines detected (%d); using synthetic grid", len(y_positions))
        y_positions = _synthetic_lines(h, w)

    return sorted(y_positions)


def _cluster_lines(y_positions: list[int], tolerance: int = 5) -> list[int]:
    if not y_positions:
        return []
    sorted_ys = sorted(y_positions)
    clusters: list[list[int]] = [[sorted_ys[0]]]
    for y in sorted_ys[1:]:
        if y - clusters[-1][-1] <= tolerance:
            clusters[-1].append(y)
        else:
            clusters.append([y])
    return [int(np.mean(c)) for c in clusters]


def _synthetic_lines(h: int, w: int) -> list[int]:
    """Generate evenly-spaced ruled lines assuming ~8mm spacing on A4 at 150dpi."""
    dpi = max(72, w / 8.27)  # A4 width = 8.27 inches
    spacing_px = int(8.0 / 25.4 * dpi)
    spacing_px = max(spacing_px, 20)
    top_margin = int(h * 0.08)
    bottom_margin = int(h * 0.05)
    lines = list(range(top_margin + spacing_px, h - bottom_margin, spacing_px))
    return lines


def compute_scale(profile: UserProfile, line_spacing_px: float) -> float:
    """Compute glyph scale factor to match the background's ruled line spacing."""
    from handsynth.config import SCALE_MAX_WARN, SCALE_MIN_WARN

    scale = line_spacing_px / max(profile.metrics.avg_line_height_px, 1)
    if scale < SCALE_MIN_WARN:
        logger.warning(
            "Scale factor %.2f is very small (handwriting larger than line spacing). "
            "Consider using a manual scale override.",
            scale,
        )
    if scale > SCALE_MAX_WARN:
        logger.warning(
            "Scale factor %.2f is very large. "
            "Consider using a manual scale override.",
            scale,
        )
    return scale


def wrap_text(
    text: str,
    profile: UserProfile,
    scale: float,
    left_margin: int,
    right_margin: int,
) -> list[str]:
    """Word-wrap text to fit within the margin, returning a list of line strings.

    Paragraph breaks (double newlines) become empty string entries which cause
    the compositor to skip a ruled line.
    """
    try:
        import pyphen
        dic = pyphen.Pyphen(lang="en_US")
    except ImportError:
        dic = None
        logger.warning("pyphen not installed; hyphenation disabled")

    usable_w = right_margin - left_margin
    avg_char_w = profile.metrics.avg_char_width_px * scale
    avg_word_gap = profile.metrics.avg_word_gap_px * scale

    def word_width(word: str) -> float:
        w = 0.0
        i = 0
        while i < len(word):
            # Check bigram first
            if i + 1 < len(word):
                bg = word[i] + word[i + 1]
                if bg in profile.glyphs:
                    glyphs = profile.glyphs[bg]
                    w += glyphs[0][0].width_px * scale
                    i += 2
                    continue
            char = word[i]
            if char in profile.glyphs:
                w += profile.glyphs[char][0][0].width_px * scale
            else:
                w += avg_char_w * 0.5
            i += 1
        return w

    output_lines: list[str] = []
    paragraphs = text.split("\n\n")

    for para_idx, paragraph in enumerate(paragraphs):
        if para_idx > 0:
            output_lines.append("")  # blank line between paragraphs

        words = paragraph.split()
        if not words:
            output_lines.append("")
            continue

        current_line: list[str] = []
        current_width = 0.0

        for word in words:
            ww = word_width(word) + avg_word_gap
            if not current_line:
                current_line.append(word)
                current_width = word_width(word)
            elif current_width + avg_word_gap + word_width(word) <= usable_w:
                current_line.append(word)
                current_width += avg_word_gap + word_width(word)
            else:
                # Try hyphenation
                hyphenated = False
                if dic:
                    parts = dic.inserted(word, hyphen="\x00").split("\x00")
                    # Try splitting at each hyphenation point from the end
                    for split_at in range(len(parts) - 1, 0, -1):
                        prefix = "".join(parts[:split_at]) + "-"
                        suffix = "".join(parts[split_at:])
                        if current_width + avg_word_gap + word_width(prefix) <= usable_w:
                            current_line.append(prefix)
                            output_lines.append(" ".join(current_line))
                            current_line = [suffix]
                            current_width = word_width(suffix)
                            hyphenated = True
                            break

                if not hyphenated:
                    output_lines.append(" ".join(current_line))
                    current_line = [word]
                    current_width = word_width(word)

        if current_line:
            output_lines.append(" ".join(current_line))

    return output_lines
