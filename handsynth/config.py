from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
PROFILES_DIR = BASE_DIR / "profiles"
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"
ASSETS_DIR = BASE_DIR / "assets"

TARGET_CHAR_HEIGHT = 64  # all glyphs normalized to this height in pixels

# ---------------------------------------------------------------------------
# The Synthetic Prompt String
# Engineered to cover all 26 lowercase, 26 uppercase, 10 digits, AND all 9
# exit-zone × entry-zone transition types in minimal character count.
#
# Exit zones:  top (b,o,v,w)  |  descender (f,g,j,p,q,y)  |  baseline (rest)
# Transition matrix — example words:
#   top→top:         bowing (b→o, o→w)
#   top→baseline:    bowing (w→i), prove (v→e), zones (o→n)
#   top→descender:   enjoy (o→y)
#   baseline→top:    prove (r→o), zones (z→o)
#   baseline→baseline: bowing (i→n), quaff (u→a), enjoy (e→n)
#   baseline→descender: bowing (n→g), quaff (a→f), enjoy (n→j)
#   descender→top:   enjoy (j→o)
#   descender→baseline: quaff (q→u), prove (p→r), sledge (g→e)
#   descender→descender: quaff (f→f)
# ---------------------------------------------------------------------------

PROMPT_LINES = (
    "bowing quaff prove enjoy zones vex myth thick sledge black",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "0123456789",
)

PROMPT_WORD_SEQUENCES = {
    0: ["bowing", "quaff", "prove", "enjoy", "zones", "vex", "myth", "thick", "sledge", "black"],
    1: ["ABCDEFGHIJKLMNOPQRSTUVWXYZ"],
    2: ["0123456789"],
}

PROMPT_CHAR_SEQUENCES = {
    0: list("bowingquaffproveenjoyzonesvexmyththicksledgeblack"),
    1: list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
    2: list("0123456789"),
}

# Bigrams extracted from Line 1 — adjacent pairs that form meaningful stylistic joins
BIGRAM_LIST = [
    "bo", "ow", "wi", "in", "ng",       # bowing
    "qu", "ua", "af", "ff",             # quaff
    "pr", "ro", "ov", "ve",             # prove
    "en", "nj", "jo", "oy",            # enjoy
    "zo", "on", "ne", "es",            # zones
    "ex",                               # vex
    "my", "yt", "th",                   # myth / thick
    "hi", "ic", "ck",                   # thick
    "sl", "le", "ed", "dg", "ge",      # sledge
    "bl", "la", "ac",                   # black
]

EXIT_ZONE_MAP: dict[str, str] = {
    **{c: "top" for c in "bovw"},
    **{c: "descender" for c in "fgjpqy"},
    **{c: "baseline" for c in "acdeghiklmnrstuxz"},
    **{c.upper(): "baseline" for c in "abcdefghijklmnopqrstuvwxyz"},
    **{d: "baseline" for d in "0123456789"},
}

# Y-offset (pixels, at TARGET_CHAR_HEIGHT scale) applied to the character
# following a given exit zone, to reflect how the pen arrives.
EXIT_ZONE_Y_OFFSETS: dict[str, float] = {
    "top": -3.5,
    "baseline": 0.0,
    "descender": 2.0,
}

# ---------------------------------------------------------------------------
# Segmentation / validation thresholds
# ---------------------------------------------------------------------------
TROCR_MATCH_RATE_THRESHOLD = 0.80   # below this → SegmentationWarning
QUALITY_GATE_MIN_DARK_RATIO = 0.02  # image too light
QUALITY_GATE_MAX_DARK_RATIO = 0.40  # image too dark
MAX_DESKEW_ANGLE_DEG = 15.0

# ---------------------------------------------------------------------------
# Synthesis defaults
# ---------------------------------------------------------------------------
SCALE_MIN_WARN = 0.4
SCALE_MAX_WARN = 2.5
OUTPUT_PDF_DPI = 150
