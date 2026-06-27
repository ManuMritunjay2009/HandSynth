"""Tests for VibeEngine jitter and variation cycling."""

import numpy as np
import pytest

from handsynth.synthesis.vibe_engine import VibeEngine


def test_jitter_within_bounds():
    vibe = VibeEngine(rng_seed=42)
    for _ in range(200):
        j = vibe.next_jitter("a", "baseline")
        assert -2.0 <= j.rot <= 2.0
        assert -6.0 <= j.dy <= 6.0   # drift ±2.5 + offset ±3.5


def test_drift_resets_each_line():
    vibe = VibeEngine(rng_seed=0)
    # Accumulate drift on one line
    for _ in range(50):
        vibe.next_jitter("n", "baseline")
    vibe.reset_line()
    # After reset, drift starts from 0 so first jitter dy = lig_offset only
    j = vibe.next_jitter("a", "baseline")
    # With drift=0 and lig_offset=0 for baseline, |dy| should be small (just the random step)
    assert abs(j.dy) < 3.0


def test_variation_cycles():
    vibe = VibeEngine(rng_seed=123)
    seen = set()
    n_vars = 3
    for _ in range(30):
        idx = vibe.next_variation("a", n_vars)
        seen.add(idx)
    assert seen == {0, 1, 2}


def test_variation_single():
    vibe = VibeEngine()
    for _ in range(10):
        assert vibe.next_variation("z", 1) == 0


def test_exit_zone_y_offset():
    vibe = VibeEngine(rng_seed=7)
    vibe.reset_line()
    # With zero accumulated drift (reset), the dy is close to the lig_offset
    # For top exit (offset = -3.5), dy should be negative-ish
    j = vibe.next_jitter("a", "top")
    # dy = drift_step + (-3.5), and drift_step is small (sigma=0.6)
    assert j.dy < 0   # net negative due to top offset
