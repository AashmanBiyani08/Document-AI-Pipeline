"""
make_bundle.py - builds one big test document: samples/big/bundle_50.pdf (50 pages, every kind of page),
with its answer key samples/big/labels.csv (what each page is) and OCR answer keys in samples/big/truth/.

What it is for: checking that the pipeline keeps up with a big upload (speed, memory, the screen), and giving
the learning part more pages to practise on.

The 50 pages come as 41 "documents" in a fixed, shuffled order, like a real bundle from an office:
  * 29 pages: all 20 test samples (digital text, tables, scans, a phone photo, handwriting, a blank page,
              Hindi, Tamil, Chinese, French/Spanish/German)
  * 16 pages: photocopies - digital sample pages printed and scanned again, from clean to poor
  *  3 pages: scanned sideways or upside down
  *  2 pages: scanned blank pages (the empty back of a sheet)

Run it from the project folder:   python src/make_bundle.py
"""

import csv
import random
import shutil
from pathlib import Path

import pymupdf as fitz
from PIL import Image

import make_samples as M  # the scanner simulation (scanify), page pictures and A4 pages from the test set

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"
OUT = SAMPLES / "big"
NAME = "bundle_50.pdf"

# How rough each photocopy is, from a good office scanner to an old copy. dpi and quality are the scanner's
# resolution and JPEG quality; the rest goes to make_samples.scanify.
ROUGH = [
    ("clean office scan", 200, 85, dict(tilt=0.4, noise=8)),
    ("average photocopy", 150, 70, dict(tilt=-1.2, noise=18, blur=0.4, contrast=0.9, speckles=300)),
    ("poor copy", 130, 50, dict(tilt=2.0, noise=26, blur=0.6, contrast=0.75, speckles=900)),
    ("old yellowed copy", 150, 60, dict(tilt=-0.8, noise=20, blur=0.5, contrast=0.85, speckles=500,
                                        yellow=True, gray=False)),
]
# Digital pages that get printed and scanned again (Hindi and Tamil included: their scans need OCR anyway)
PHOTOCOPIES = [("sample_01.pdf", 1), ("sample_02.pdf", 1), ("sample_02.pdf", 2), ("sample_02.pdf", 3),
               ("sample_02.pdf", 4), ("sample_03.pdf", 1), ("sample_04.pdf", 1), ("sample_05.pdf", 1),
               ("sample_05.pdf", 2), ("sample_06.pdf", 1), ("sample_12.pdf", 1), ("sample_13.pdf", 1),
               ("sample_15.pdf", 1), ("sample_16.pdf", 1), ("sample_17.pdf", 1), ("sample_19.pdf", 1)]
# Pages fed into the scanner the wrong way round: (file, page, degrees the content is turned)
TURNED = [("sample_01.pdf", 1, 90), ("sample_04.pdf", 1, 180), ("sample_16.pdf", 1, 270)]
GARBLED = {"sample_12.pdf", "sample_17.pdf"}  # their text layer is garbled, so it can't be an OCR answer key


def answer_key():
    """(file, page) -> (page type, language) from the test set's labels.csv"""
    with open(SAMPLES / "labels.csv", encoding="utf-8") as f:
        return {(r["file"], int(r["page"])): (r["page_type"], r["language"]) for r in csv.DictReader(f)}


def main():
    random.seed(2026)  # the same "random" grain and the same page order every run
    key = answer_key()
    sources = {f: fitz.open(SAMPLES / f) for f in {f for f, _ in key} if f.endswith(".pdf")}

    # Each unit is one "document" of the bundle: a list of pages, each (how to add it, its label row)
    units = []
    for f in sorted({f for f, _ in key}):
        pages = sorted(p for g, p in key if g == f)
        units.append([("original", f, p, *key[(f, p)]) for p in pages])
    for i, (f, p) in enumerate(PHOTOCOPIES):
        units.append([("photocopy", f, p, "scanned", key[(f, p)][1], i % len(ROUGH))])
    for f, p, turn in TURNED:
        units.append([("turned", f, p, "scanned", key[(f, p)][1], turn)])
    units += [[("blank scan", None, None, "blank", "none")] for _ in range(2)]
    random.Random(7).shuffle(units)

    OUT.mkdir(exist_ok=True)
    truth_dir = OUT / "truth"
    shutil.rmtree(truth_dir, ignore_errors=True)
    truth_dir.mkdir()
    doc, rows = fitz.open(), []
    for unit in units:
        for kind, f, p, page_type, lang, *extra in unit:
            n = len(doc) + 1
            if kind == "original" and f.endswith(".pdf"):
                doc.insert_pdf(sources[f], from_page=p - 1, to_page=p - 1)
                made_from = f"{f} page {p}"
            elif kind == "original":  # the phone photo (sample_20.jpg) becomes a page
                M.add_image_page(doc, Image.open(SAMPLES / f).convert("RGB"), quality=82)
                made_from = f"{f} (phone photo)"
            elif kind == "photocopy":
                name, dpi, quality, rough = ROUGH[extra[0]]
                M.add_image_page(doc, M.scanify(M.page_to_image(sources[f][p - 1], dpi), **rough), quality)
                made_from = f"{name} of {f} page {p}"
            elif kind == "turned":
                turn = extra[0]
                img = M.scanify(M.page_to_image(sources[f][p - 1], 150), tilt=0.5, noise=15, speckles=200)
                M.add_image_page(doc, img.rotate(turn, expand=True), quality=65)
                made_from = f"scan of {f} page {p}, turned {turn} degrees"
            else:  # the empty back of a sheet: white paper, a little scanner grain and dust
                img = M.scanify(Image.new("RGB", (1240, 1754), (250, 250, 247)), noise=10, speckles=60)
                M.add_image_page(doc, img, quality=70)
                made_from = "scanned blank page"
            # OCR answer key: the original's own key for scans, the digital page's text for new scans of it
            src_truth = SAMPLES / "truth" / f"{Path(f).stem}_p{p}.txt" if f else None
            if kind == "original" and src_truth and src_truth.exists():
                shutil.copy(src_truth, truth_dir / f"bundle_50_p{n}.txt")
            elif kind in ("photocopy", "turned") and f not in GARBLED:
                (truth_dir / f"bundle_50_p{n}.txt").write_text(sources[f][p - 1].get_text().strip() + "\n",
                                                                encoding="utf-8")
            rows.append([NAME, n, page_type, lang, made_from])

    doc.set_metadata({"title": NAME, "author": "Document AI Pipeline test set", "creator": "make_bundle.py"})
    doc.save(OUT / NAME, garbage=4, deflate=True)
    with open(OUT / "labels.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "page", "page_type", "language", "made_from"])
        w.writerows(rows)
    kinds = {}
    for r in rows:
        kinds[r[2]] = kinds.get(r[2], 0) + 1
    size = (OUT / NAME).stat().st_size / 1e6
    print(f"Made {OUT / NAME}: {len(doc)} pages, {size:.1f} MB | " + ", ".join(f"{v} {k}" for k, v in kinds.items()))
    print(f"Answer keys: {OUT / 'labels.csv'} (page types), {len(list(truth_dir.glob('*.txt')))} OCR texts in {truth_dir}")


if __name__ == "__main__":
    main()
