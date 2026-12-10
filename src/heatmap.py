"""
heatmap.py - a picture of the page with every piece of text coloured by how sure the reading is.

  blue   exact text taken from the PDF (nothing to doubt)
  green  OCR was sure (SURE % or more)
  amber  OCR was fairly sure (between REVIEW_BELOW % and SURE %)
  red    OCR was unsure (below REVIEW_BELOW %, the same limit at which a page is flagged for a person):
         look at these first; on photos they are often handwriting, stamps or folds

On scanned pages the boxes are drawn on the straightened grey picture the OCR read (the boxes are in its pixels);
on digital pages on the page itself. Lines read by the local AI have no position, so they are only counted.

    python src/heatmap.py samples/sample_08.pdf      ->  output/heatmap/sample_08_p1.png ...
"""

import io
import sys
from pathlib import Path

from PIL import Image, ImageDraw

import pipeline as P

SURE = 90  # % and above: green
COLORS = {"pdf": (37, 99, 235), "sure": (22, 163, 74), "fair": (217, 119, 6), "unsure": (220, 38, 38)}
LABELS = {"pdf": "exact PDF text", "sure": f"sure ({SURE}%+)", "fair": f"fairly sure ({P.REVIEW_BELOW}-{SURE}%)",
          "unsure": f"unsure (below {P.REVIEW_BELOW}%): check"}


def band(conf):
    return "sure" if conf >= SURE else "fair" if conf >= P.REVIEW_BELOW else "unsure"


def _boxes(r, page=None, dpi=110):
    """(picture, [(band, box in picture pixels, text, conf)], lines without a position)."""
    ocr = r.get("ocr") or {}
    lines = ocr.get("lines") or []
    placed = [ln for ln in lines if ln.get("box") and ln["box"][2] > ln["box"][0] and ln["box"][3] > ln["box"][1]]
    picture = ocr.get("_gray_jpg") or ocr.get("_cleaned_png")  # grey if kept: shadows stay readable
    if picture and placed:
        img = Image.open(io.BytesIO(picture)).convert("RGB")
        return img, [(band(ln["conf"]), ln["box"], ln["text"], ln["conf"]) for ln in placed], len(lines) - len(placed)
    if page is None:
        return None, [], len(lines)
    pix = page.get_pixmap(dpi=dpi)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    zoom = dpi / 72
    out = [("pdf", [v * zoom for v in s["bbox"]], s["text"], 100.0)
           for s in r.get("segments", []) if s.get("source") == "PDF text" and s.get("bbox")]
    return img, out, len(lines)


def confidence_map(r, page=None, dpi=110):
    """The page picture with coloured boxes, as PNG bytes, and a count per colour: (png or None, {band: n},
    lines without a position). `page` (the PyMuPDF page) is needed for digital pages."""
    img, boxes, unplaced = _boxes(r, page, dpi)
    counts = {b: 0 for b in COLORS}
    if img is None:
        return None, counts, unplaced
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    width = max(2, round(max(img.size) / 600))  # the same look on small and large pictures
    for b, (x0, y0, x1, y1), _, _ in boxes:
        counts[b] += 1
        c = COLORS[b]
        draw.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], fill=c + (60,), outline=c + (230,), width=width)
    out = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
    buf = io.BytesIO()
    out.save(buf, format="PNG", optimize=True)
    return buf.getvalue(), counts, unplaced


def unsure_lines(r):
    """The lines OCR was least sure of (below REVIEW_BELOW %), surest last: [(text, conf)]."""
    lines = (r.get("ocr") or {}).get("lines") or []
    return sorted(((ln["text"], ln["conf"]) for ln in lines if ln["conf"] < P.REVIEW_BELOW), key=lambda x: x[1])


def main():
    out = Path(__file__).resolve().parent.parent / "output" / "heatmap"
    out.mkdir(parents=True, exist_ok=True)
    for path in sys.argv[1:]:
        data = Path(path).read_bytes()
        doc = P.open_document(data, Path(path).name)
        results = P.process_pages(list(doc), "Auto", "auto", workers=P.READ_WORKERS)
        for r in results:
            png, counts, unplaced = confidence_map(r, doc[r["page"] - 1])
            if png:
                f = out / f"{Path(path).stem}_p{r['page']}.png"
                f.write_bytes(png)
                print(f"{f}: " + ", ".join(f"{n} {LABELS[b]}" for b, n in counts.items() if n)
                      + (f", {unplaced} without a position" if unplaced else ""))


if __name__ == "__main__":
    main()
