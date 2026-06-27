"""Character segmentation: VPP primary path + connected-component fallback.

Given a word strip (binary 2-D array) and the list of characters expected in
that strip (from PROMPT_CHAR_SEQUENCES), returns a list of (x_start, x_end)
pixel boundary pairs, one per character.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from handsynth.config import OUTPUTS_DIR

logger = logging.getLogger(__name__)


class SegmentationWarning(Exception):
    """Raised when confidence is too low but we produced a best-effort result."""


def segment_line_into_words(
    line_strip: np.ndarray,
    word_list: list[str],
    debug: bool = False,
    debug_label: str = "",
) -> list[np.ndarray]:
    """Split a full line strip into individual word strips.

    For lines with a single "word" (Line 2 uppercase, Line 3 digits) the
    whole strip is returned as-is. For Line 1 (10 words) we find 9 valley
    cuts in the vertical projection profile.
    """
    n_words = len(word_list)
    if n_words == 1:
        return [line_strip]

    n_cuts = n_words - 1
    h, w = line_strip.shape
    vp = np.sum(line_strip, axis=0).astype(float)
    vp_smooth = gaussian_filter1d(vp, sigma=4)

    # Find all local minima
    minima, props = find_peaks(-vp_smooth, prominence=vp_smooth.mean() * 0.15)

    # If not enough, lower prominence threshold progressively
    for factor in [0.10, 0.05, 0.01]:
        if len(minima) >= n_cuts:
            break
        minima, props = find_peaks(-vp_smooth, prominence=vp_smooth.mean() * factor)

    # Select the n_cuts deepest minima (by vp_smooth value — smaller = deeper)
    if len(minima) >= n_cuts:
        depths = vp_smooth[minima]
        chosen_idx = np.argsort(depths)[:n_cuts]
        cut_positions = sorted(minima[chosen_idx])
    else:
        # Emergency: divide evenly
        logger.warning("Word segmentation: only %d minima found, expected %d; dividing evenly", len(minima), n_cuts)
        cut_positions = [int(w * i / n_words) for i in range(1, n_words)]

    if debug:
        _save_debug_cuts(line_strip, cut_positions, debug_label)

    # Build word strips from cut positions
    boundaries = [0] + list(cut_positions) + [w]
    strips = []
    for i in range(n_words):
        x0, x1 = boundaries[i], boundaries[i + 1]
        strips.append(line_strip[:, x0:x1])
    return strips


def segment_word_into_chars(
    word_strip: np.ndarray,
    char_list: list[str],
    debug: bool = False,
    debug_label: str = "",
) -> list[tuple[int, int]]:
    """Segment a word strip into individual character boundary pairs.

    Primary: Vertical Projection Profile valleys.
    Fallback: Connected Components analysis.
    Returns list of (x_start, x_end) tuples, length == len(char_list).
    """
    n = len(char_list)
    if n == 1:
        return [(0, word_strip.shape[1])]

    h, w = word_strip.shape
    cuts = _vpp_segment(word_strip, n)

    if cuts is None:
        cuts = _cc_segment(word_strip, n)

    if cuts is None:
        # Last resort: even division
        logger.warning("Char segmentation: even division fallback for %s", "".join(char_list))
        cuts = [int(w * i / n) for i in range(1, n)]

    if debug:
        _save_debug_cuts(word_strip, cuts, debug_label)

    boundaries = [0] + sorted(cuts) + [w]
    return [(boundaries[i], boundaries[i + 1]) for i in range(n)]


# ---------------------------------------------------------------------------
# VPP path
# ---------------------------------------------------------------------------

def _vpp_segment(strip: np.ndarray, n: int) -> list[int] | None:
    """Return n-1 cut x-positions via VPP valleys, or None if not found."""
    h, w = strip.shape
    vp = np.sum(strip, axis=0).astype(float)
    vp_smooth = gaussian_filter1d(vp, sigma=1.5)

    n_cuts = n - 1
    min_dist = max(2, w // (n * 2))

    minima, _ = find_peaks(-vp_smooth, distance=min_dist)
    if len(minima) < n_cuts:
        return None

    # Score by valley depth (smaller vp_smooth value = deeper valley)
    depths = vp_smooth[minima]

    # Non-maximum suppression: for minima closer than min_sep, keep the deeper
    min_sep = w / (n * 1.5)
    selected: list[int] = []
    order = np.argsort(depths)  # ascending: deepest first
    used = np.zeros(len(minima), dtype=bool)
    for idx in order:
        if used[idx]:
            continue
        pos = minima[idx]
        # Mark neighbors within min_sep as used
        for j, other_pos in enumerate(minima):
            if abs(int(other_pos) - int(pos)) < min_sep:
                used[j] = True
        selected.append(int(pos))
        if len(selected) == n_cuts:
            break

    if len(selected) < n_cuts:
        return None
    return selected


# ---------------------------------------------------------------------------
# CC fallback
# ---------------------------------------------------------------------------

def _cc_segment(strip: np.ndarray, n: int) -> list[int] | None:
    """Segment via connected components; handles 'i' dots and 't' crossbars."""
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(strip, connectivity=8)

    # Filter out background (label 0) and tiny noise blobs
    mean_area = np.mean(stats[1:, cv2.CC_STAT_AREA]) if n_labels > 1 else 1
    valid = []
    small = []
    for label in range(1, n_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if area < 10:
            continue
        if area < mean_area * 0.15:
            small.append(label)
        else:
            valid.append(label)

    # Merge small fragments (dots, crossbars) into nearest large component by x-center
    def x_center(lbl):
        return stats[lbl, cv2.CC_STAT_LEFT] + stats[lbl, cv2.CC_STAT_WIDTH] / 2

    for s in small:
        sc = x_center(s)
        nearest = min(valid, key=lambda v: abs(x_center(v) - sc), default=None)
        if nearest is not None:
            # Merge by updating stats of nearest to encompass s
            left = min(stats[nearest, cv2.CC_STAT_LEFT], stats[s, cv2.CC_STAT_LEFT])
            right = max(
                stats[nearest, cv2.CC_STAT_LEFT] + stats[nearest, cv2.CC_STAT_WIDTH],
                stats[s, cv2.CC_STAT_LEFT] + stats[s, cv2.CC_STAT_WIDTH],
            )
            stats[nearest, cv2.CC_STAT_LEFT] = left
            stats[nearest, cv2.CC_STAT_WIDTH] = right - left

    # Sort valid CCs by x position
    valid.sort(key=lambda v: stats[v, cv2.CC_STAT_LEFT])

    if len(valid) == n:
        cuts = []
        for i in range(n - 1):
            right_of_cur = stats[valid[i], cv2.CC_STAT_LEFT] + stats[valid[i], cv2.CC_STAT_WIDTH]
            left_of_next = stats[valid[i + 1], cv2.CC_STAT_LEFT]
            cuts.append((right_of_cur + left_of_next) // 2)
        return cuts

    if len(valid) < n:
        # Try to sub-split the widest CC
        if not valid:
            return None
        widest = max(valid, key=lambda v: stats[v, cv2.CC_STAT_WIDTH])
        x0 = stats[widest, cv2.CC_STAT_LEFT]
        x1 = x0 + stats[widest, cv2.CC_STAT_WIDTH]
        sub_strip = strip[:, x0:x1]
        deficit = n - len(valid)  # how many extra chars are hiding in the widest CC
        sub_cuts = _vpp_segment(sub_strip, deficit + 1)
        if sub_cuts:
            # Convert sub_cuts back to full-strip x coordinates
            all_cuts = []
            for i, v in enumerate(valid):
                if v == widest:
                    for sc in sub_cuts:
                        all_cuts.append(x0 + sc)
                else:
                    right = stats[v, cv2.CC_STAT_LEFT] + stats[v, cv2.CC_STAT_WIDTH]
                    if i + 1 < len(valid):
                        left_next = stats[valid[i + 1], cv2.CC_STAT_LEFT]
                        all_cuts.append((right + left_next) // 2)
            if len(all_cuts) >= n - 1:
                return sorted(all_cuts)[: n - 1]

    if len(valid) > n:
        # Too many CCs: merge the two closest consecutive ones until we reach n
        while len(valid) > n:
            gaps = []
            for i in range(len(valid) - 1):
                r = stats[valid[i], cv2.CC_STAT_LEFT] + stats[valid[i], cv2.CC_STAT_WIDTH]
                l = stats[valid[i + 1], cv2.CC_STAT_LEFT]
                gaps.append(l - r)
            merge_at = int(np.argmin(gaps))
            left_cc = valid[merge_at]
            right_cc = valid[merge_at + 1]
            # Expand left_cc to encompass right_cc
            new_right = stats[right_cc, cv2.CC_STAT_LEFT] + stats[right_cc, cv2.CC_STAT_WIDTH]
            stats[left_cc, cv2.CC_STAT_WIDTH] = new_right - stats[left_cc, cv2.CC_STAT_LEFT]
            valid.pop(merge_at + 1)
        cuts = []
        for i in range(n - 1):
            right = stats[valid[i], cv2.CC_STAT_LEFT] + stats[valid[i], cv2.CC_STAT_WIDTH]
            left_next = stats[valid[i + 1], cv2.CC_STAT_LEFT]
            cuts.append((right + left_next) // 2)
        return cuts

    return None


# ---------------------------------------------------------------------------
# Debug utilities
# ---------------------------------------------------------------------------

def _save_debug_cuts(strip: np.ndarray, cuts: list[int], label: str) -> None:
    try:
        debug_dir = OUTPUTS_DIR / "debug"
        debug_dir.mkdir(parents=True, exist_ok=True)
        annotated = cv2.cvtColor(strip, cv2.COLOR_GRAY2BGR)
        h = annotated.shape[0]
        for x in cuts:
            cv2.line(annotated, (x, 0), (x, h), (0, 0, 255), 1)
        out_path = debug_dir / f"{label}.png"
        cv2.imwrite(str(out_path), annotated)
        logger.debug("Debug cuts saved to %s", out_path)
    except Exception as e:
        logger.warning("Could not save debug image: %s", e)
