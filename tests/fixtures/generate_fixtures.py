"""Generate synthetic test images programmatically (no real handwriting needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def make_synthetic_sample_image(
    output_path: Path,
    font_size: int = 36,
    width: int = 1800,
    height: int = 500,
) -> Path:
    """Create a synthetic 3-line handwriting sample image using a system font."""
    from handsynth.config import PROMPT_LINES

    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    line_height = height // (len(PROMPT_LINES) + 1)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Monaco.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()

    for i, line_text in enumerate(PROMPT_LINES):
        y = int(line_height * (i + 0.5))
        draw.text((40, y), line_text, fill=(10, 10, 10), font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(output_path))
    return output_path


def make_synthetic_background(output_path: Path, width: int = 1240, height: int = 1754) -> Path:
    """Create a simple ruled-paper background (A4 at 150dpi)."""
    img = Image.new("RGB", (width, height), color=(252, 252, 248))
    draw = ImageDraw.Draw(img)

    margin_top = int(height * 0.08)
    margin_bot = int(height * 0.05)
    spacing = int(height * 0.06)

    y = margin_top + spacing
    while y < height - margin_bot:
        draw.line([(int(width * 0.06), y), (int(width * 0.94), y)], fill=(180, 195, 210), width=1)
        y += spacing

    # Red margin line
    margin_x = int(width * 0.10)
    draw.line([(margin_x, 0), (margin_x, height)], fill=(210, 140, 140), width=2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(output_path))
    return output_path


def make_lorem_txt(output_path: Path) -> Path:
    lorem = (
        "Lorem ipsum dolor sit amet, consectetur adipiscing elit. "
        "Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. "
        "Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris "
        "nisi ut aliquip ex ea commodo consequat.\n\n"
        "Duis aute irure dolor in reprehenderit in voluptate velit esse "
        "cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat "
        "cupidatat non proident, sunt in culpa qui officia deserunt mollit "
        "anim id est laborum."
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(lorem, encoding="utf-8")
    return output_path
