#!/usr/bin/env python3
"""Compose the 12 validated 2x slide renders into a fixed-layout PDF preview."""
import argparse
from pathlib import Path

from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pages", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    images = sorted(args.pages.glob("slide-*.png"))
    if len(images) != 12:
        raise SystemExit("Expected exactly 12 final slide renders.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    document = canvas.Canvas(str(args.output), pagesize=(960, 540), pageCompression=1)
    document.setTitle("FreeTacMan multisensor fusion course presentation")
    document.setSubject("Fixed-layout preview; use the PPTX for editable text, tables and charts.")
    for index, image in enumerate(images, 1):
        reader = ImageReader(str(image))
        if reader.getSize() != (2560, 1440):
            raise SystemExit(f"Unexpected rendered page size: {image}")
        document.bookmarkPage(f"slide-{index}")
        document.addOutlineEntry(f"Slide {index}", f"slide-{index}", level=0)
        document.drawImage(reader, 0, 0, width=960, height=540)
        document.showPage()
    document.save()
    print(f"Wrote {len(images)} fixed-layout preview pages.")


if __name__ == "__main__":
    main()
