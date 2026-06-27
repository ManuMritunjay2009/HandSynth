"""End-to-end synthesis pipeline: profile + document + background → PDF."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

from PIL import Image

from handsynth.config import OUTPUT_PDF_DPI, OUTPUTS_DIR
from handsynth.synthesis.compositor import compose_pages
from handsynth.synthesis.doc_parser import parse_document
from handsynth.synthesis.layout_engine import compute_scale, detect_ruled_lines, wrap_text
from handsynth.synthesis.pdf_exporter import export_pdf
from handsynth.synthesis.profile_loader import load_profile
from handsynth.synthesis.vibe_engine import VibeEngine

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, str], None]


def _noop(pct: int, msg: str) -> None:
    pass


def synthesize(
    profile_id: str,
    document_path: str | Path,
    background_image_path: str | Path,
    output_pdf_path: str | Path | None = None,
    scale_override: float | None = None,
    rng_seed: int | None = None,
    progress_callback: ProgressCallback = _noop,
    left_margin_frac: float = 0.07,
    right_margin_frac: float = 0.93,
    top_margin_lines: int = 1,
) -> Path:
    """Convert a document to handwritten PDF in the specified profile's style.

    Returns the path to the generated PDF.
    """
    progress_callback(5, "Loading profile…")
    profile = load_profile(profile_id)
    logger.info("Loaded profile: %s (%s)", profile.profile_name, profile_id)

    progress_callback(15, "Parsing document…")
    text = parse_document(document_path)
    if not text.strip():
        raise ValueError("The source document appears to be empty.")
    logger.info("Document parsed: %d characters", len(text))

    progress_callback(25, "Analyzing background…")
    bg_image = Image.open(str(background_image_path)).convert("RGB")
    bg_w, bg_h = bg_image.size

    ruled_lines = detect_ruled_lines(bg_image)
    if len(ruled_lines) < 2:
        raise ValueError("Could not detect ruled lines in background image.")
    logger.info("Detected %d ruled lines", len(ruled_lines))

    # Compute line spacing from the median gap between consecutive lines
    gaps = [ruled_lines[i + 1] - ruled_lines[i] for i in range(len(ruled_lines) - 1)]
    line_spacing_px = float(sorted(gaps)[len(gaps) // 2])  # median gap

    if scale_override is not None:
        scale = scale_override
        logger.info("Using manual scale override: %.3f", scale)
    else:
        scale = compute_scale(profile, line_spacing_px)
        logger.info("Computed scale: %.3f", scale)

    left_margin = int(bg_w * left_margin_frac)
    right_margin = int(bg_w * right_margin_frac)

    progress_callback(35, "Wrapping text…")
    wrapped_lines = wrap_text(text, profile, scale, left_margin, right_margin)
    logger.info("Text wrapped into %d lines", len(wrapped_lines))

    progress_callback(45, "Compositing pages…")
    vibe = VibeEngine(rng_seed=rng_seed)
    page_images = compose_pages(
        bg_image=bg_image,
        wrapped_lines=wrapped_lines,
        ruled_line_ys=ruled_lines,
        profile=profile,
        scale=scale,
        left_margin=left_margin,
        right_margin=right_margin,
        vibe=vibe,
        top_margin_lines=top_margin_lines,
    )
    logger.info("Generated %d page(s)", len(page_images))

    if output_pdf_path is None:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        output_pdf_path = OUTPUTS_DIR / f"{profile_id}_output.pdf"

    progress_callback(85, f"Exporting {len(page_images)}-page PDF…")
    result = export_pdf(page_images, output_pdf_path, dpi=OUTPUT_PDF_DPI)

    progress_callback(100, "Done!")
    return result
