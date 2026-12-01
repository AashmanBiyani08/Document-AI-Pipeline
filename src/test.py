"""
test.py - first look at our samples.

For every page of every file in samples/ it prints:
  * chars  : how many characters of SELECTABLE text the page has (spaces not counted)
  * images : what share of the page area is covered by pictures (0% to 100%)
  * label  : the right answer from samples/labels.csv, so we can compare

These two numbers are the main clues the page sorter (step 2 of the plan) will use.

Run it from the project folder:   python src/test.py
"""

import csv
from pathlib import Path

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"


def load_labels():
    labels = {}
    with open(SAMPLES / "labels.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels[(row["file"], int(row["page"]))] = row["page_type"]
    return labels


def char_count(page):
    """Characters of real (selectable) text, ignoring spaces and line breaks."""
    return sum(1 for ch in page.get_text() if not ch.isspace())


def image_coverage(page):
    """Share of the page covered by images. Overlapping images are only counted once."""
    rect = page.rect
    w, h = int(rect.width), int(rect.height)
    covered = np.zeros((h, w), dtype=bool)          # one cell per point (1/72 inch)
    for info in page.get_image_info():
        box = pymupdf.Rect(info["bbox"]) & rect     # keep only the part that is on the page
        if box.is_empty:
            continue
        x0, y0 = int(box.x0 - rect.x0), int(box.y0 - rect.y0)
        x1, y1 = int(box.x1 - rect.x0), int(box.y1 - rect.y0)
        covered[y0:y1, x0:x1] = True
    return covered.mean()


def main():
    labels = load_labels()
    files = sorted(p for p in SAMPLES.iterdir() if p.suffix.lower() in {".pdf", ".jpg", ".jpeg", ".png"})
    print(f"{'file':<15}{'page':>5}{'chars':>8}{'images':>9}   label")
    print("-" * 50)
    for path in files:
        doc = pymupdf.open(path)
        if not doc.is_pdf:                 # a photo/image file: turn it into a 1-page PDF first
            doc = pymupdf.open("pdf", doc.convert_to_pdf())
        for number, page in enumerate(doc, start=1):
            chars = char_count(page)
            cover = image_coverage(page)
            label = labels.get((path.name, number), "?")
            print(f"{path.name:<15}{number:>5}{chars:>8}{cover:>8.0%}   {label}")
        print()


if __name__ == "__main__":
    main()
