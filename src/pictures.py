"""
pictures.py - save the pictures inside a PDF (logos, stamps, photos, charts) with their exact position.

For every picture placed on a page: a PNG file and where it sits - page number and box in points from the page's
top-left corner (72 points = 1 inch), plus its size in pixels. A picture used on several pages (a logo in every
letterhead) is saved once and lists every place it appears.
Left out: a picture that covers most of its page (that is a scanned page itself, not a picture on a page) and tiny
ones (dots, lines, spacers). Pictures inside a scan or a photo are part of that one picture and are not cut out.

    python src/pictures.py samples/sample_15.pdf     ->  output/pictures/sample_15/ (PNG files + pictures.json)
"""

import io
import json
import sys
import zipfile
from pathlib import Path

import pymupdf

import pipeline as P

PAGE_PICTURE = 0.8   # a picture covering 80% of its page or more is the page itself (the sorter's "scanned" limit)
TINY = 16            # pixels: smaller on either side is a dot or a line, not a picture


def _png(doc, xref, smask):
    pix = pymupdf.Pixmap(doc, xref)
    if smask:   # its see-through parts are stored separately: put them back
        try:
            pix = pymupdf.Pixmap(pix, pymupdf.Pixmap(doc, smask))
        except (RuntimeError, ValueError):
            pass
    if pix.colorspace and pix.colorspace.n > 3:   # CMYK (print colours) -> RGB, which PNG can hold
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    return pix.tobytes("png"), pix.width, pix.height


def extract(doc):
    """[{"file", "png", "width", "height", "places": [{"page", "box"}]}] for one opened document."""
    found, order = {}, []
    smasks = {}
    for page in doc:
        for x in page.get_images(full=True):
            smasks[x[0]] = x[1]
        area = page.rect.width * page.rect.height
        for info in page.get_image_info(xrefs=True):
            xref = info.get("xref") or 0
            box = pymupdf.Rect(info["bbox"]) & page.rect
            if not xref or box.is_empty:
                continue
            if box.width * box.height >= PAGE_PICTURE * area:
                continue
            if min(info.get("width", 0), info.get("height", 0)) < TINY:
                continue
            if xref not in found:
                try:
                    png, w, h = _png(doc, xref, smasks.get(xref, 0))
                except (RuntimeError, ValueError):   # a picture stored in a way PyMuPDF can't decode: skip it
                    continue
                found[xref] = {"file": f"p{page.number + 1}_picture{len(order) + 1}.png", "png": png, "width": w,
                               "height": h, "places": []}
                order.append(xref)
            found[xref]["places"].append({"page": page.number + 1, "box": [round(v, 1) for v in box]})
    return [found[x] for x in order]


def as_zip(pictures, stem):
    """The pictures as one ZIP: the PNG files and pictures.json (where each one sits)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in pictures:
            z.writestr(f"{stem}_pictures/{p['file']}", p["png"])
        z.writestr(f"{stem}_pictures/pictures.json", json.dumps(
            [{k: v for k, v in p.items() if k != "png"} for p in pictures], indent=1))
    return buf.getvalue()


def main():
    out_root = Path(__file__).resolve().parent.parent / "output" / "pictures"
    for path in sys.argv[1:]:
        doc = P.open_document(Path(path).read_bytes(), Path(path).name)
        pics = extract(doc)
        out = out_root / Path(path).stem
        out.mkdir(parents=True, exist_ok=True)
        for p in pics:
            (out / p["file"]).write_bytes(p["png"])
        (out / "pictures.json").write_text(json.dumps([{k: v for k, v in p.items() if k != "png"} for p in pics],
                                                      indent=1))
        print(f"{path}: {len(pics)} picture(s) saved in {out}")
        for p in pics:
            print(f"  {p['file']}  {p['width']}x{p['height']} px  at " +
                  "; ".join(f"page {pl['page']} {pl['box']}" for pl in p["places"]))


if __name__ == "__main__":
    main()
