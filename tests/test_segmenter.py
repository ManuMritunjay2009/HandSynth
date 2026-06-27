"""Tests for the VPP + CC segmentation logic."""

import numpy as np
import pytest

from handsynth.ingestion.segmenter import segment_line_into_words, segment_word_into_chars


def _make_word_strip(word: str, char_w: int = 20, char_h: int = 40, gap: int = 5) -> np.ndarray:
    """Create a synthetic binary strip with one block per character separated by gaps."""
    n = len(word)
    total_w = n * char_w + (n - 1) * gap
    strip = np.zeros((char_h, total_w), dtype=np.uint8)
    for i in range(n):
        x0 = i * (char_w + gap)
        x1 = x0 + char_w
        # Fill most of the char height (leave top/bottom 5px clear for realism)
        strip[5:char_h - 5, x0:x1] = 255
    return strip


def test_segment_word_correct_count():
    word = "bowing"  # 6 chars
    strip = _make_word_strip(word)
    boundaries = segment_word_into_chars(strip, list(word))
    assert len(boundaries) == len(word)


def test_segment_word_boundaries_cover_full_width():
    word = "quaff"
    strip = _make_word_strip(word)
    boundaries = segment_word_into_chars(strip, list(word))
    assert boundaries[0][0] == 0
    assert boundaries[-1][1] == strip.shape[1]


def test_segment_word_no_overlap():
    word = "prove"
    strip = _make_word_strip(word)
    boundaries = segment_word_into_chars(strip, list(word))
    for i in range(len(boundaries) - 1):
        assert boundaries[i][1] <= boundaries[i + 1][0] + 2  # allow 2px tolerance


def test_segment_single_char():
    strip = np.ones((40, 30), dtype=np.uint8) * 255
    boundaries = segment_word_into_chars(strip, ["a"])
    assert len(boundaries) == 1
    assert boundaries[0] == (0, 30)


def test_segment_line_into_words_single_word():
    """Lines 2 and 3 have only one 'word'; the whole strip is returned."""
    word = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    strip = _make_word_strip(word, char_w=12, gap=3)
    result = segment_line_into_words(strip, [word])
    assert len(result) == 1
    assert result[0].shape == strip.shape


def test_segment_line_into_words_multiple():
    """Line 1 has 10 words."""
    from handsynth.config import PROMPT_WORD_SEQUENCES
    words = PROMPT_WORD_SEQUENCES[0]  # 10 words
    # Build a strip with 10 "word blobs" separated by clear gaps
    word_w = 80
    gap_w = 20
    total_w = len(words) * word_w + (len(words) - 1) * gap_w
    h = 50
    strip = np.zeros((h, total_w), dtype=np.uint8)
    for i in range(len(words)):
        x0 = i * (word_w + gap_w)
        strip[10:40, x0: x0 + word_w] = 255

    result = segment_line_into_words(strip, words)
    assert len(result) == len(words)
