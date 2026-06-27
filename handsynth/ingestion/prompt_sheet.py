"""Generates the printable prompt sheet PDF the user will fill in."""

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.pdfgen import canvas as rl_canvas

from handsynth.config import ASSETS_DIR, PROMPT_LINES


def generate_prompt_sheet(output_path: Path | None = None) -> Path:
    output_path = output_path or ASSETS_DIR / "prompts" / "prompt_sheet.pdf"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    page_w, page_h = A4
    c = rl_canvas.Canvas(str(output_path), pagesize=A4)

    margin_left = 20 * mm
    margin_right = page_w - 20 * mm
    usable_w = margin_right - margin_left

    # -----------------------------------------------------------------------
    # Title and instructions
    # -----------------------------------------------------------------------
    c.setFont("Helvetica-Bold", 16)
    c.drawCentredString(page_w / 2, page_h - 20 * mm, "HandSynth — Handwriting Sample Sheet")

    c.setFont("Helvetica", 9)
    instructions = (
        "Write each line exactly as shown (BLOCK PRINT — not cursive). "
        "Fill in all THREE sample rows for each line. "
        "Use a blue or black pen on a flat, well-lit surface."
    )
    text_obj = c.beginText(margin_left, page_h - 30 * mm)
    text_obj.setFont("Helvetica", 9)
    for word in instructions.split():
        pass  # just draw as a single line — it fits
    c.drawString(margin_left, page_h - 30 * mm, instructions)

    # -----------------------------------------------------------------------
    # For each prompt line: draw reference text + 3 ruled writing rows
    # -----------------------------------------------------------------------
    row_height = 14 * mm
    section_gap = 8 * mm
    ref_font_size = 11
    label_font_size = 8

    y_cursor = page_h - 42 * mm

    for line_idx, prompt_text in enumerate(PROMPT_LINES):
        # Section header
        c.setFont("Helvetica-Bold", 10)
        c.drawString(margin_left, y_cursor, f"Line {line_idx + 1}:")
        y_cursor -= 5 * mm

        # Reference text (ghosted)
        c.setFont("Courier", ref_font_size)
        c.setFillColorRGB(0.6, 0.6, 0.6)
        c.drawString(margin_left, y_cursor, prompt_text)
        c.setFillColorRGB(0, 0, 0)
        y_cursor -= 2 * mm

        # Three sample rows
        for sample_idx in range(3):
            # Sample label
            c.setFont("Helvetica", label_font_size)
            c.setFillColorRGB(0.5, 0.5, 0.5)
            c.drawString(margin_left, y_cursor - 2 * mm, f"Sample {sample_idx + 1}")
            c.setFillColorRGB(0, 0, 0)

            # Baseline rule (solid)
            baseline_y = y_cursor - row_height * 0.65
            c.setStrokeColorRGB(0.3, 0.3, 0.8)
            c.setLineWidth(0.8)
            c.line(margin_left, baseline_y, margin_right, baseline_y)

            # x-height guide (dashed, lighter)
            xheight_y = baseline_y + row_height * 0.45
            c.setStrokeColorRGB(0.7, 0.7, 0.9)
            c.setDash(3, 4)
            c.setLineWidth(0.4)
            c.line(margin_left, xheight_y, margin_right, xheight_y)

            # Ascender guide (very light dashed)
            asc_y = baseline_y + row_height * 0.75
            c.setStrokeColorRGB(0.85, 0.85, 0.95)
            c.line(margin_left, asc_y, margin_right, asc_y)
            c.setDash()  # reset dash
            c.setStrokeColorRGB(0, 0, 0)

            y_cursor -= row_height + 3 * mm

        y_cursor -= section_gap

    # -----------------------------------------------------------------------
    # Footer
    # -----------------------------------------------------------------------
    c.setFont("Helvetica-Oblique", 8)
    c.setFillColorRGB(0.5, 0.5, 0.5)
    c.drawCentredString(
        page_w / 2,
        15 * mm,
        "HandSynth MVP · After filling in all rows, photograph the sheet in good light and upload.",
    )

    c.save()
    return output_path
