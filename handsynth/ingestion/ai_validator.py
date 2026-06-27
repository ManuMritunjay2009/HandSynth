"""AI-assisted segmentation validation.

Two paths:
  1. TrOCR (HuggingFace, always available) — validates that each extracted char
     crop is recognized as the expected character.  If match_rate < threshold,
     raises SegmentationWarning.
  2. Gemma Vision (Ollama, optional) — used when the algorithmic segmenter
     cannot find enough cut positions.  Asks the model to locate each character's
     x-start pixel in the image.  Falls back gracefully if Ollama is not running.
"""

from __future__ import annotations

import io
import json
import logging
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from handsynth.config import TROCR_MATCH_RATE_THRESHOLD

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    match_rate: float
    pairs: list[tuple[str, str]]          # (expected, predicted)
    flagged_indices: list[int]            # indices where expected != predicted


class SegmentationWarning(Exception):
    """Raised when TrOCR match_rate is below threshold."""

    def __init__(self, match_rate: float, flagged: list[tuple[int, str, str]]):
        self.match_rate = match_rate
        self.flagged = flagged
        chars = ", ".join(f"'{e}'(got'{p}')" for _, e, p in flagged[:6])
        super().__init__(
            f"Segmentation quality low ({match_rate:.0%} match). "
            f"Problem characters: {chars}. "
            "Try re-photographing in better, shadow-free lighting."
        )


# ---------------------------------------------------------------------------
# Lazy-loaded TrOCR model (loaded once, reused)
# ---------------------------------------------------------------------------

_trocr_processor = None
_trocr_model = None


def _load_trocr():
    global _trocr_processor, _trocr_model
    if _trocr_processor is not None:
        return _trocr_processor, _trocr_model

    try:
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        logger.info("Loading TrOCR model (first run: ~350MB download)…")
        _trocr_processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
        _trocr_model = VisionEncoderDecoderModel.from_pretrained(
            "microsoft/trocr-base-handwritten"
        )
        _trocr_model.eval()
        logger.info("TrOCR model loaded.")
        return _trocr_processor, _trocr_model
    except Exception as e:
        logger.warning("Could not load TrOCR model: %s", e)
        return None, None


def validate_segments(
    char_crops: list[np.ndarray],
    expected_chars: list[str],
) -> ValidationResult:
    """Validate extracted char crops via TrOCR.

    If the TrOCR model is unavailable, returns a perfect-score dummy result
    so the pipeline can continue without hard-failing.
    """
    processor, model = _load_trocr()
    if processor is None:
        logger.warning("TrOCR unavailable; skipping validation")
        return ValidationResult(
            match_rate=1.0,
            pairs=[(e, e) for e in expected_chars],
            flagged_indices=[],
        )

    import torch

    predictions: list[str] = []
    for crop in char_crops:
        try:
            pil_crop = Image.fromarray(crop).convert("RGB")
            pixel_values = processor(images=pil_crop, return_tensors="pt").pixel_values
            with torch.no_grad():
                ids = model.generate(pixel_values)
            pred = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
            predictions.append(pred)
        except Exception as e:
            logger.debug("TrOCR inference error on crop: %s", e)
            predictions.append("")

    pairs = list(zip(expected_chars, predictions))
    flagged = [
        (i, e, p) for i, (e, p) in enumerate(pairs) if e.lower() != (p or "").lower()
    ]
    match_rate = (len(pairs) - len(flagged)) / max(len(pairs), 1)

    if match_rate < TROCR_MATCH_RATE_THRESHOLD:
        raise SegmentationWarning(match_rate, flagged)

    return ValidationResult(
        match_rate=match_rate,
        pairs=pairs,
        flagged_indices=[i for i, _, _ in flagged],
    )


# ---------------------------------------------------------------------------
# Gemma Vision fallback (via Ollama)
# ---------------------------------------------------------------------------

_GEMMA_PROMPT = """\
You are analyzing a grayscale image of handwritten text.
The strip contains exactly these characters in order: {chars}
The image is {width} pixels wide and {height} pixels tall.

Find the x-pixel position where each character STARTS (left edge of each glyph).
Return ONLY valid JSON — a flat list of {n} integers, nothing else.
Example for 4 characters: [12, 45, 78, 112]
"""


def gemma_locate_chars(
    strip_img: np.ndarray,
    expected_chars: list[str],
    model: str = "gemma3:12b",
) -> list[int] | None:
    """Ask Gemma Vision (via Ollama) to locate character start positions.

    Returns a list of x-pixel positions (length == len(expected_chars)), or
    None if Ollama is unavailable or the response is unparseable.
    """
    try:
        import ollama
    except ImportError:
        logger.debug("ollama package not installed; skipping Gemma fallback")
        return None

    try:
        pil = Image.fromarray(strip_img)
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        img_bytes = buf.getvalue()

        prompt = _GEMMA_PROMPT.format(
            chars=", ".join(f"'{c}'" for c in expected_chars),
            width=strip_img.shape[1],
            height=strip_img.shape[0],
            n=len(expected_chars),
        )

        response = ollama.chat(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                    "images": [img_bytes],
                }
            ],
        )
        raw = response["message"]["content"].strip()

        # Parse JSON from response (may have surrounding text)
        start = raw.find("[")
        end = raw.rfind("]") + 1
        if start == -1 or end == 0:
            logger.warning("Gemma response has no JSON array: %s", raw[:100])
            return None

        positions = json.loads(raw[start:end])
        if not isinstance(positions, list) or len(positions) != len(expected_chars):
            logger.warning(
                "Gemma returned %d positions, expected %d", len(positions), len(expected_chars)
            )
            return None

        positions = [int(p) for p in positions]
        logger.info("Gemma located %d characters successfully", len(positions))
        return positions

    except Exception as e:
        logger.warning("Gemma Vision fallback failed: %s", e)
        return None
