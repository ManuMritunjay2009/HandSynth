"""End-to-end integration test using programmatically generated sample images."""

import pytest
from pathlib import Path


@pytest.fixture(scope="session")
def synthetic_fixtures(tmp_path_factory):
    """Generate all fixtures needed for the end-to-end test."""
    base = tmp_path_factory.mktemp("fixtures")
    from tests.fixtures.generate_fixtures import (
        make_lorem_txt,
        make_synthetic_background,
        make_synthetic_sample_image,
    )
    # 3 sample images
    samples = []
    for i in range(3):
        p = make_synthetic_sample_image(base / f"sample_{i}.jpg")
        samples.append(p)
    bg = make_synthetic_background(base / "background.jpg")
    doc = make_lorem_txt(base / "lorem.txt")
    return {"samples": samples, "background": bg, "document": doc}


def test_build_profile(synthetic_fixtures, tmp_path):
    from handsynth.config import PROFILES_DIR
    from handsynth.ingestion.profile_builder import build_profile

    # Override PROFILES_DIR for test isolation
    import handsynth.config as cfg
    original = cfg.PROFILES_DIR
    cfg.PROFILES_DIR = tmp_path / "profiles"

    try:
        profile_id = build_profile(
            profile_name="test_user",
            sample_image_paths=synthetic_fixtures["samples"],
        )
        assert profile_id is not None
        profile_dir = cfg.PROFILES_DIR / profile_id
        assert (profile_dir / "profile.json").exists()
        import json
        data = json.loads((profile_dir / "profile.json").read_text())
        assert "char_assets" in data
        assert len(data["char_assets"]) > 0
    finally:
        cfg.PROFILES_DIR = original


def test_layout_engine_detect_lines(synthetic_fixtures):
    from PIL import Image
    from handsynth.synthesis.layout_engine import detect_ruled_lines

    bg = Image.open(str(synthetic_fixtures["background"]))
    lines = detect_ruled_lines(bg)
    assert len(lines) >= 3
    assert all(isinstance(y, int) for y in lines)


def test_wrap_text(synthetic_fixtures, tmp_path):
    """Test text wrapping without a real profile by mocking metrics."""
    from handsynth.synthesis.layout_engine import wrap_text
    from handsynth.synthesis.profile_loader import Metrics, UserProfile

    profile = UserProfile(
        profile_id="test",
        profile_name="test",
        profile_dir=tmp_path,
        metrics=Metrics(
            avg_char_height_px=64,
            avg_char_width_px=32,
            avg_word_gap_px=20,
            avg_line_height_px=80,
            slant_angle_deg=0,
            stroke_width_avg_px=3,
            baseline_y_fraction=0.73,
            ink_color_rgb=(10, 10, 10),
        ),
        glyphs={},
    )

    text = "The quick brown fox jumps over the lazy dog. " * 10
    lines = wrap_text(text, profile, scale=1.0, left_margin=80, right_margin=1160)
    assert len(lines) > 0
    assert all(isinstance(line, str) for line in lines)


def test_vibe_engine_jitter_bounds():
    from handsynth.synthesis.vibe_engine import VibeEngine
    vibe = VibeEngine(rng_seed=42)
    for _ in range(500):
        j = vibe.next_jitter("a", "baseline")
        assert -2.01 <= j.rot <= 2.01
