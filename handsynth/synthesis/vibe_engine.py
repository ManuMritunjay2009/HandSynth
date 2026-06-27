"""Stochastic style mimicry: variation cycling, micro-jitter, ligature Y-offsets."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from handsynth.config import EXIT_ZONE_Y_OFFSETS


@dataclass
class Jitter:
    dx: float   # kerning offset in pixels
    dy: float   # vertical baseline drift + ligature Y-offset
    rot: float  # rotation in degrees


class VibeEngine:
    """Produces per-character jitter and cycles through variation buckets.

    A single VibeEngine instance is created per synthesis job so that counters
    persist across pages.
    """

    def __init__(self, rng_seed: int | None = None):
        self._rng = np.random.default_rng(rng_seed)
        self._counters: dict[str, int] = defaultdict(int)
        self._drift: float = 0.0

    def reset_line(self) -> None:
        """Reset cumulative baseline drift at the start of each new line."""
        self._drift = 0.0

    def next_variation(self, key: str, n_variations: int) -> int:
        """Return the next variation index for a given character/bigram key.

        Uses round-robin with a 15% chance of skipping one slot to avoid
        a mechanical repeating pattern.
        """
        if n_variations <= 1:
            return 0
        idx = self._counters[key] % n_variations
        self._counters[key] += 1
        # 15% chance: skip one slot
        if self._rng.random() < 0.15:
            self._counters[key] += 1
        return idx % n_variations

    def next_jitter(self, char: str, prev_exit_zone: str) -> Jitter:
        """Compute per-character jitter.

        Components:
        - rot: Gaussian ±0.7°, clamped to ±2° — per-character rotation
        - baseline drift: random walk σ=0.6px per step, clamped to ±2.5px
        - dx: kerning jitter σ=0.4px
        - lig_offset: deterministic Y-shift based on previous letter's exit zone
        """
        rot = float(np.clip(self._rng.normal(0.0, 0.7), -2.0, 2.0))

        step = self._rng.normal(0.0, 0.6)
        self._drift = float(np.clip(self._drift + step, -2.5, 2.5))

        dx = float(self._rng.normal(0.0, 0.4))

        lig_offset = EXIT_ZONE_Y_OFFSETS.get(prev_exit_zone, 0.0)

        return Jitter(dx=dx, dy=self._drift + lig_offset, rot=rot)
