"""Orchestrates the full ingestion pipeline: preprocess → segment → validate → normalize → save."""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from handsynth.config import (
    BIGRAM_LIST,
    PROFILES_DIR,
    PROMPT_CHAR_SEQUENCES,
    PROMPT_WORD_SEQUENCES,
)
from handsynth.ingestion.ai_validator import SegmentationWarning, gemma_locate_chars, validate_segments
from handsynth.ingestion.normalizer import CharAsset, ProfileMetrics, extract_metrics, normalize_char
from handsynth.ingestion.preprocessor import SegmentationError, extract_line_strips, preprocess_image
from handsynth.ingestion.segmenter import segment_line_into_words, segment_word_into_chars

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, str], None]


def _noop(pct: int, msg: str) -> None:
    pass


def build_profile(
    profile_name: str,
    sample_image_paths: list[str | Path],
    progress_callback: ProgressCallback = _noop,
    debug: bool = False,
) -> str:
    """Run the full ingestion pipeline for 2-3 handwriting sample images.

    Returns the profile_id string. The profile is saved to PROFILES_DIR/{profile_id}/.
    """
    if not (2 <= len(sample_image_paths) <= 3):
        raise ValueError(f"Expected 2–3 sample images, got {len(sample_image_paths)}")

    profile_id = f"{profile_name.lower().replace(' ', '_')}_{datetime.now(timezone.utc).strftime('%Y%m%d')}_{uuid.uuid4().hex[:6]}"
    profile_dir = PROFILES_DIR / profile_id
    profile_dir.mkdir(parents=True, exist_ok=True)

    progress_callback(5, "Starting ingestion…")

    # char_label → list of CharAsset (one per sample)
    char_assets: dict[str, list[dict]] = {}
    all_strips_per_sample: list[list[np.ndarray]] = []
    all_assets_per_sample: list[list[CharAsset]] = []
    warnings: list[str] = []
    raw_images: list[np.ndarray] = []  # colour originals for ink colour extraction

    n_samples = len(sample_image_paths)
    for sample_idx, img_path in enumerate(sample_image_paths):
        pct_base = 10 + sample_idx * 25
        progress_callback(pct_base, f"Processing sample {sample_idx + 1}/{n_samples}…")

        # Load colour original for ink colour extraction
        raw = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        raw_images.append(raw)

        # Preprocess
        binary = preprocess_image(img_path)
        progress_callback(pct_base + 5, f"Sample {sample_idx + 1}: preprocessed")

        # Extract 3 line strips
        strips = extract_line_strips(binary, n_lines=3)
        all_strips_per_sample.append(strips)
        progress_callback(pct_base + 10, f"Sample {sample_idx + 1}: line strips extracted")

        sample_assets: list[CharAsset] = []
        # Process each line strip
        for line_idx, strip in enumerate(strips):
            word_list = PROMPT_WORD_SEQUENCES[line_idx]
            char_sequence = PROMPT_CHAR_SEQUENCES[line_idx]

            # Segment into words
            word_strips = segment_line_into_words(
                strip,
                word_list,
                debug=debug,
                debug_label=f"s{sample_idx}_L{line_idx}_words",
            )

            # Segment each word into characters
            char_pos = 0  # position in char_sequence
            for word_idx, (word, word_strip) in enumerate(zip(word_list, word_strips)):
                expected_chars = list(word)
                char_pos_end = char_pos + len(expected_chars)
                expected_seq = char_sequence[char_pos:char_pos_end]

                boundaries = _segment_with_ai_fallback(
                    word_strip,
                    expected_seq,
                    debug=debug,
                    debug_label=f"s{sample_idx}_L{line_idx}_W{word_idx}",
                )

                # Validate via TrOCR
                char_crops = [word_strip[:, x0:x1] for x0, x1 in boundaries]
                try:
                    validate_segments(char_crops, expected_seq)
                except SegmentationWarning as w:
                    warnings.append(str(w))
                    logger.warning("Sample %d, line %d, word %d: %s", sample_idx, line_idx, word_idx, w)

                # Normalize and save each character
                for ci, (char_label, (x0, x1)) in enumerate(zip(expected_seq, boundaries)):
                    crop = word_strip[:, x0:x1]
                    rel_path = Path("chars") / char_label / f"var_{sample_idx}.png"
                    out_path = profile_dir / rel_path
                    asset = normalize_char(crop, strip, char_label, sample_idx, out_path)
                    asset.image_path = str(rel_path)
                    sample_assets.append(asset)

                    if char_label not in char_assets:
                        char_assets[char_label] = []
                    char_assets[char_label].append(asdict(asset))

                char_pos = char_pos_end

        # Extract bigrams from Line 0 (lowercase line)
        _extract_bigrams(
            strips[0],
            word_strips=segment_line_into_words(strips[0], PROMPT_WORD_SEQUENCES[0]),
            sample_idx=sample_idx,
            profile_dir=profile_dir,
            char_assets=char_assets,
        )

        all_assets_per_sample.append(sample_assets)
        progress_callback(pct_base + 20, f"Sample {sample_idx + 1}: characters extracted")

    # Compute profile metrics from sample 0
    metrics = extract_metrics(all_strips_per_sample[0], [all_assets_per_sample[0]])
    # Refine ink colour from raw colour image
    if raw_images:
        metrics = _refine_ink_color(metrics, raw_images[0])

    progress_callback(90, "Saving profile…")
    _save_profile(
        profile_dir=profile_dir,
        profile_id=profile_id,
        profile_name=profile_name,
        sample_count=n_samples,
        metrics=metrics,
        char_assets=char_assets,
        warnings=warnings,
    )

    progress_callback(100, f"Profile '{profile_name}' created successfully.")
    logger.info("Profile saved: %s", profile_dir)
    return profile_id


def _segment_with_ai_fallback(
    word_strip: np.ndarray,
    expected_chars: list[str],
    debug: bool,
    debug_label: str,
) -> list[tuple[int, int]]:
    """Try algorithmic segmentation; fall back to Gemma Vision if needed."""
    from handsynth.ingestion.segmenter import SegmentationWarning as SW

    boundaries = segment_word_into_chars(
        word_strip, expected_chars, debug=debug, debug_label=debug_label
    )
    # Check plausibility: no boundary wider than 4× average
    if boundaries:
        widths = [x1 - x0 for x0, x1 in boundaries]
        mean_w = np.mean(widths)
        if any(w > mean_w * 4 for w in widths):
            logger.warning("Suspicious boundary width; trying Gemma fallback")
            positions = gemma_locate_chars(word_strip, expected_chars)
            if positions and len(positions) == len(expected_chars):
                w_total = word_strip.shape[1]
                starts = positions + [w_total]
                boundaries = [(starts[i], starts[i + 1]) for i in range(len(expected_chars))]

    return boundaries


def _extract_bigrams(
    line0_strip: np.ndarray,
    word_strips: list[np.ndarray],
    sample_idx: int,
    profile_dir: Path,
    char_assets: dict[str, list[dict]],
) -> None:
    """Extract bigram image assets from Line 0."""
    from handsynth.config import BIGRAM_LIST

    word_list = PROMPT_WORD_SEQUENCES[0]
    char_sequence = PROMPT_CHAR_SEQUENCES[0]

    char_pos = 0
    for word, word_strip in zip(word_list, word_strips):
        expected_chars = list(word)
        char_pos_end = char_pos + len(expected_chars)
        expected_seq = char_sequence[char_pos:char_pos_end]

        boundaries = segment_word_into_chars(word_strip, expected_seq)

        # Find consecutive pairs that match a known bigram
        for ci in range(len(expected_seq) - 1):
            bigram = expected_seq[ci] + expected_seq[ci + 1]
            if bigram not in BIGRAM_LIST:
                continue

            x0 = boundaries[ci][0]
            x1 = boundaries[ci + 1][1]
            bigram_crop = word_strip[:, x0:x1]

            rel_path = Path("bigrams") / bigram / f"var_{sample_idx}.png"
            out_path = profile_dir / rel_path
            asset = normalize_char(bigram_crop, line0_strip, bigram, sample_idx, out_path)
            asset.image_path = str(rel_path)
            asset.char = bigram

            if bigram not in char_assets:
                char_assets[bigram] = []
            char_assets[bigram].append(asdict(asset))

        char_pos = char_pos_end


def _refine_ink_color(metrics: ProfileMetrics, bgr_image: np.ndarray) -> ProfileMetrics:
    """Replace placeholder ink colour with actual darkest pixels from colour image."""
    if bgr_image is None:
        return metrics
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    _, dark_mask = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)
    if dark_mask.sum() == 0:
        return metrics
    dark_pixels = bgr_image[dark_mask > 0]  # shape (N, 3) BGR
    mean_bgr = dark_pixels.mean(axis=0)
    ink_rgb = (int(mean_bgr[2]), int(mean_bgr[1]), int(mean_bgr[0]))
    from dataclasses import replace
    return ProfileMetrics(
        avg_char_height_px=metrics.avg_char_height_px,
        avg_char_width_px=metrics.avg_char_width_px,
        avg_word_gap_px=metrics.avg_word_gap_px,
        avg_line_height_px=metrics.avg_line_height_px,
        slant_angle_deg=metrics.slant_angle_deg,
        stroke_width_avg_px=metrics.stroke_width_avg_px,
        baseline_y_fraction=metrics.baseline_y_fraction,
        ink_color_rgb=ink_rgb,
    )


def _save_profile(
    profile_dir: Path,
    profile_id: str,
    profile_name: str,
    sample_count: int,
    metrics: ProfileMetrics,
    char_assets: dict[str, list[dict]],
    warnings: list[str],
) -> None:
    profile_data = {
        "profile_id": profile_id,
        "profile_name": profile_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sample_count": sample_count,
        "metrics": {
            "avg_char_height_px": round(metrics.avg_char_height_px, 2),
            "avg_char_width_px": round(metrics.avg_char_width_px, 2),
            "avg_word_gap_px": round(metrics.avg_word_gap_px, 2),
            "avg_line_height_px": round(metrics.avg_line_height_px, 2),
            "slant_angle_deg": round(metrics.slant_angle_deg, 3),
            "stroke_width_avg_px": round(metrics.stroke_width_avg_px, 2),
            "baseline_y_fraction": round(metrics.baseline_y_fraction, 3),
            "ink_color_rgb": list(metrics.ink_color_rgb),
        },
        "char_assets": char_assets,
        "warnings": warnings,
    }
    with open(profile_dir / "profile.json", "w", encoding="utf-8") as f:
        json.dump(profile_data, f, indent=2, ensure_ascii=False)
