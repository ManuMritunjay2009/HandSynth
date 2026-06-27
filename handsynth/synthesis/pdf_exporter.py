"""Exports a list of PIL page images as a multi-page PDF using ReportLab."""

from __future__ import annotations

import io
import logging
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)


def export_pdf(
    page_images: list[Image.Image],
    output_path: str | Path,
    dpi: int = 150,
) -> Path:
    """Write page_images to a PDF file and return the output path."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas as rl_canvas

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    page_w, page_h = A4  # points (1pt = 1/72 inch)

    c = rl_canvas.Canvas(str(output_path), pagesize=A4)
    for page_img in page_images:
        buf = io.BytesIO()
        page_img.convert("RGB").save(buf, format="JPEG", quality=92)
        buf.seek(0)
        c.drawImage(ImageReader(buf), 0, 0, width=page_w, height=page_h)
        c.showPage()
    c.save()

    logger.info("PDF written: %s (%d pages)", output_path, len(page_images))
    return output_path
