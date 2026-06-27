"""Composites character glyphs onto a background canvas to produce page images."""

from __future__ import annotations

import logging
from collections import defaultdict

from PIL import Image

from handsynth.synthesis.profile_loader import UserProfile
from handsynth.synthesis.vibe_engine import VibeEngine

logger = logging.getLogger(__name__)


def compose_pages(
    bg_image: Image.Image,
    wrapped_lines: list[str],
    ruled_line_ys: list[int],
    profile: UserProfile,
    scale: float,
    left_margin: int,
    right_margin: int,
    vibe: VibeEngine,
    top_margin_lines: int = 1,
) -> list[Image.Image]:
    """Render all wrapped text lines onto background pages.

    Returns a list of PIL Image objects (one per page).
    """
    available_ys = ruled_line_ys[top_margin_lines:]  # skip first ruled line (margin)
    lines_per_page = len(available_ys)
    if lines_per_page == 0:
        raise ValueError("No ruled lines available after top margin.")

    pages: list[Image.Image] = []
    variation_counters: dict[str, int] = defaultdict(int)

    line_idx = 0
    while line_idx < len(wrapped_lines):
        # Start a new page
        canvas = bg_image.copy().convert("RGBA")
        page_line_ys = available_ys[:lines_per_page]

        for slot_idx, baseline_y in enumerate(page_line_ys):
            if line_idx >= len(wrapped_lines):
                break
            line_text = wrapped_lines[line_idx]
            line_idx += 1

            if not line_text.strip():
                continue  # blank line = skip this ruled line

            vibe.reset_line()
            _render_line(
                canvas=canvas,
                line_text=line_text,
                baseline_y=baseline_y,
                profile=profile,
                scale=scale,
                left_margin=left_margin,
                right_margin=right_margin,
                vibe=vibe,
                variation_counters=variation_counters,
            )

        pages.append(canvas.convert("RGB"))

    if not pages:
        pages.append(bg_image.copy().convert("RGB"))

    return pages


def _render_line(
    canvas: Image.Image,
    line_text: str,
    baseline_y: int,
    profile: UserProfile,
    scale: float,
    left_margin: int,
    right_margin: int,
    vibe: VibeEngine,
    variation_counters: dict[str, int],
) -> None:
    avg_char_w = profile.metrics.avg_char_width_px * scale
    avg_word_gap = profile.metrics.avg_word_gap_px * scale

    cursor_x = float(left_margin)
    prev_exit_zone = "baseline"

    words = line_text.split(" ")
    for word_i, word in enumerate(words):
        chars = list(word)
        i = 0
        while i < len(chars):
            # Try bigram first
            if i + 1 < len(chars):
                bigram = chars[i] + chars[i + 1]
                if bigram in profile.glyphs:
                    cursor_x, prev_exit_zone = _place_glyph(
                        canvas, bigram, profile, scale, cursor_x, baseline_y,
                        prev_exit_zone, vibe, variation_counters,
                    )
                    i += 2
                    continue

            # Single character
            char = chars[i]
            if char in profile.glyphs:
                cursor_x, prev_exit_zone = _place_glyph(
                    canvas, char, profile, scale, cursor_x, baseline_y,
                    prev_exit_zone, vibe, variation_counters,
                )
            else:
                # Unknown character (punctuation, special) — advance cursor
                cursor_x += avg_char_w * 0.5
                logger.debug("Unknown char '%s' in synthesis; skipping", char)
            i += 1

        # Word gap
        if word_i < len(words) - 1:
            cursor_x += avg_word_gap


def _place_glyph(
    canvas: Image.Image,
    key: str,
    profile: UserProfile,
    scale: float,
    cursor_x: float,
    baseline_y: int,
    prev_exit_zone: str,
    vibe: VibeEngine,
    variation_counters: dict[str, int],
) -> tuple[float, str]:
    """Place one glyph (char or bigram) on the canvas and advance the cursor.

    Returns (new_cursor_x, exit_zone).
    """
    glyph_variants = profile.glyphs[key]
    n_vars = len(glyph_variants)
    var_idx = vibe.next_variation(key, n_vars)
    variation_counters[key] = (variation_counters[key] + 1) % max(n_vars, 1)

    meta, pil_img = glyph_variants[var_idx]
    jitter = vibe.next_jitter(key[0] if key else "", prev_exit_zone)

    # Scale glyph
    new_w = max(1, int(meta.width_px * scale))
    new_h = max(1, int(meta.height_px * scale))
    scaled = pil_img.resize((new_w, new_h), Image.LANCZOS)

    # Apply rotation
    if abs(jitter.rot) > 0.1:
        scaled = scaled.rotate(jitter.rot, expand=True, resample=Image.BICUBIC)

    # Compute paste position: align baseline_y of glyph to the ruled line
    baseline_in_glyph = int(meta.baseline_y * scale)
    paste_x = int(cursor_x + jitter.dx)
    paste_y = int(baseline_y - baseline_in_glyph + jitter.dy)

    # Composite onto canvas using alpha mask
    alpha = scaled.split()[3]
    canvas.paste(scaled, (paste_x, paste_y), mask=alpha)

    new_cursor_x = cursor_x + new_w + jitter.dx
    return new_cursor_x, meta.exit_zone
