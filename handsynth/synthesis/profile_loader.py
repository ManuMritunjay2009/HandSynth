"""Loads a saved profile.json + character PNG assets into memory."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from handsynth.config import PROFILES_DIR

logger = logging.getLogger(__name__)


@dataclass
class GlyphMeta:
    char: str
    sample_idx: int
    image_path: Path
    width_px: int
    height_px: int
    baseline_y: int
    exit_zone: str
    entry_zone: str


@dataclass
class Metrics:
    avg_char_height_px: float
    avg_char_width_px: float
    avg_word_gap_px: float
    avg_line_height_px: float
    slant_angle_deg: float
    stroke_width_avg_px: float
    baseline_y_fraction: float
    ink_color_rgb: tuple[int, int, int]


@dataclass
class UserProfile:
    profile_id: str
    profile_name: str
    profile_dir: Path
    metrics: Metrics
    # char/bigram → list of (GlyphMeta, PIL.Image RGBA)
    glyphs: dict[str, list[tuple[GlyphMeta, Image.Image]]]


def load_profile(profile_id: str) -> UserProfile:
    profile_dir = PROFILES_DIR / profile_id
    json_path = profile_dir / "profile.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Profile not found: {profile_id}")

    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    m = data["metrics"]
    metrics = Metrics(
        avg_char_height_px=float(m["avg_char_height_px"]),
        avg_char_width_px=float(m["avg_char_width_px"]),
        avg_word_gap_px=float(m["avg_word_gap_px"]),
        avg_line_height_px=float(m["avg_line_height_px"]),
        slant_angle_deg=float(m["slant_angle_deg"]),
        stroke_width_avg_px=float(m["stroke_width_avg_px"]),
        baseline_y_fraction=float(m["baseline_y_fraction"]),
        ink_color_rgb=tuple(m["ink_color_rgb"]),
    )

    glyphs: dict[str, list[tuple[GlyphMeta, Image.Image]]] = {}
    ink_r, ink_g, ink_b = metrics.ink_color_rgb

    for char_key, asset_list in data["char_assets"].items():
        entries = []
        for a in asset_list:
            img_path = profile_dir / a["image_path"]
            if not img_path.exists():
                logger.warning("Missing glyph image: %s", img_path)
                continue
            pil_img = Image.open(str(img_path)).convert("RGBA")
            # Tint: apply ink colour to the RGB channels (alpha stays as ink mask)
            r, g, b, alpha = pil_img.split()
            tinted = Image.merge(
                "RGBA",
                (
                    Image.new("L", pil_img.size, ink_r),
                    Image.new("L", pil_img.size, ink_g),
                    Image.new("L", pil_img.size, ink_b),
                    alpha,
                ),
            )
            meta = GlyphMeta(
                char=a["char"],
                sample_idx=a["sample_idx"],
                image_path=img_path,
                width_px=a["width_px"],
                height_px=a["height_px"],
                baseline_y=a["baseline_y"],
                exit_zone=a["exit_zone"],
                entry_zone=a.get("entry_zone", "baseline"),
            )
            entries.append((meta, tinted))
        if entries:
            glyphs[char_key] = entries

    return UserProfile(
        profile_id=profile_id,
        profile_name=data["profile_name"],
        profile_dir=profile_dir,
        metrics=metrics,
        glyphs=glyphs,
    )


def list_profiles() -> list[dict]:
    """Return a list of profile summary dicts for the web UI."""
    if not PROFILES_DIR.exists():
        return []
    profiles = []
    for d in sorted(PROFILES_DIR.iterdir()):
        json_path = d / "profile.json"
        if not json_path.exists():
            continue
        try:
            with open(json_path, encoding="utf-8") as f:
                data = json.load(f)
            profiles.append({
                "profile_id": data["profile_id"],
                "profile_name": data["profile_name"],
                "created_at": data.get("created_at", ""),
                "sample_count": data.get("sample_count", 0),
                "char_count": len(data.get("char_assets", {})),
            })
        except Exception as e:
            logger.warning("Could not read profile %s: %s", d.name, e)
    return profiles
