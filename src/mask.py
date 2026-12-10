"""
mask.py - Phase 3a: find personal data and hide it (Aadhaar, PAN, phone numbers, bank details, e-mail).

Finding (find):
  - Aadhaar     12 digits in groups of 4. Real ones pass the official Verhoeff checksum and never start with 0 or 1;
                a number that fails is still taken when the document itself says Aadhaar (a form's "Aadhaar number").
  - PAN         5 letters, 4 digits, 1 letter; the 4th letter says who holds it (P person, C company, ...). One with
                another 4th letter is still taken when the document says PAN.
  - Phone       Indian mobile numbers: 10 digits starting 6-9, with or without +91 / 0.
  - Bank        IFSC codes (4 letters, 0, 6 letters/digits); account numbers (9-18 digits) written after "account",
                "A/c" or "खाता"; card numbers (16 digits that pass the Luhn check banks use).
  - E-mail      name@domain.
  Hiding a little too much is the safer mistake, so the document's own words are allowed to decide.

Hiding (mask_text, mask_pdf):
  - In text, all but the last 4 letters/digits become X (the way banks show an account: XXXX XXXX 2222).
  - In the PDF, pages with real text: the value is removed from the page (a redaction: the letters are deleted,
    not just covered, so they can't be copied out) and a black box is left in its place.
  - Scanned pages and photos: the page becomes the cleaned-up scan the OCR read, with black boxes over the values
    (their place found from the OCR line they were read in).

From the terminal:
    python src/mask.py sample_19.pdf     -> output/masked/sample_19_masked.pdf, and lists what was hidden
"""

import re
import sys
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# Verhoeff checksum tables (the check UIDAI uses for Aadhaar numbers)
_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
      [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
      [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
      [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
      [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 7, 6, 8, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
      [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]


def verhoeff_ok(digits):
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


def luhn_ok(digits):
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


PAN_HOLDERS = "ABCEFGHJLPT"   # 4th letter of a PAN: A association, C company, F firm, H family (HUF), P person, ...
AADHAAR_WORDS = re.compile(r"(?i)aadha?ar|आधार|uidai")
PAN_WORDS = re.compile(r"(?i)\bpan\b|पैन")
KINDS = {  # kind -> pattern; group 1 (if any) is the value to hide
    "Aadhaar number": re.compile(r"(?<![\d])(\d{4}[ -]?\d{4}[ -]?\d{4})(?![\d])"),
    "Card number": re.compile(r"(?<![\d])(\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4})(?![\d])"),
    "PAN": re.compile(r"\b([A-Z]{5}\d{4}[A-Z])\b"),
    "IFSC code": re.compile(r"\b([A-Z]{4}0[A-Z0-9]{6})\b"),
    "Phone number": re.compile(r"(?<![\d+])((?:\+91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5})(?![\d])"),
    "Email address": re.compile(r"\b([\w.+-]+@[\w-]+\.[\w.-]*\w)"),
    "Bank account number": re.compile(r"(?i)(?:a/c|account|खाता)[^\d\n]{0,25}\n?[^\d\n]{0,25}?(\d[\d ]{7,20}\d)\b"),
}


def find(text):
    """Personal data in a text: [{"kind", "value", "start", "end"}], in reading order, no overlaps."""
    says_aadhaar, says_pan = bool(AADHAAR_WORDS.search(text)), bool(PAN_WORDS.search(text))
    found = []
    for kind, pattern in KINDS.items():
        for m in pattern.finditer(text):
            value = m.group(1)
            digits = re.sub(r"\D", "", value)
            if kind == "Aadhaar number" and not (says_aadhaar or (digits[0] not in "01" and verhoeff_ok(digits))):
                continue
            if kind == "Card number" and not luhn_ok(digits):
                continue
            if kind == "PAN" and not (says_pan or value[3] in PAN_HOLDERS):
                continue
            if kind == "Bank account number" and not 9 <= len(digits) <= 18:
                continue
            found.append({"kind": kind, "value": value, "start": m.start(1), "end": m.end(1)})
    # a longer match first; at the same place, a value written after its own label ("Bank account no.") wins
    found.sort(key=lambda f: (f["start"], -(f["end"] - f["start"]), f["kind"] != "Bank account number"))
    out = []
    for f in found:  # a longer match wins: a card number is not also an Aadhaar number + 4 digits
        if out and f["start"] < out[-1]["end"]:
            continue
        out.append(f)
    return out


def hidden(value):
    """All but the last 4 letters/digits become X; e-mail: the first letter and the domain stay."""
    if "@" in value:
        name, domain = value.split("@", 1)
        return name[:1] + "X" * (len(name) - 1) + "@" + domain
    keep = len(re.sub(r"\W", "", value)) - 4
    out = []
    for ch in value:
        if ch.isalnum() and keep > 0:
            out.append("X")
            keep -= 1
        else:
            out.append(ch)
    return "".join(out)


def mask_text(text):
    """(text with every value hidden, what was found)"""
    found = find(text)
    for f in reversed(found):
        text = text[:f["start"]] + hidden(f["value"]) + text[f["end"]:]
    return text, found


def kinds(text):
    """The kinds of personal data in a text (for the summary)."""
    return sorted({f["kind"] for f in find(text)})


# ------------------------------------------------------------------ the PDF

def _flexible(value):
    """A pattern for the value that allows any spacing between its characters (OCR spacing varies)."""
    return re.compile(r"\s*".join(re.escape(ch) for ch in value if not ch.isspace()))


def _boxes_in_lines(value, lines, pad=4):
    """Where the value sits on the cleaned scan: in the OCR line it was read in, at the same share of the line's
    width as its place in the line's text (letters are roughly equally wide), with a little margin."""
    out, pattern = [], _flexible(value)
    for ln in lines:
        m = pattern.search(ln["text"])
        if m and ln.get("box"):
            x0, y0, x1, y1 = ln["box"]
            n = max(1, len(ln["text"]))
            a, b = x0 + (x1 - x0) * m.start() / n, x0 + (x1 - x0) * m.end() / n
            slack = (x1 - x0) / n   # one letter's width on each side
            out.append((a - slack - pad, y0 - pad, b + slack + pad, y1 + pad))
    return out


def _zoom(ocr, page):
    """Picture pixels per page point, when the cleaned scan still has the page's shape (not cut out of a photo)."""
    pix = pymupdf.Pixmap(ocr["_cleaned_png"]) if ocr.get("_cleaned_png") else None
    if not pix or abs(pix.width / pix.height - page.rect.width / page.rect.height) > 0.01:
        return None
    return pix.width / page.rect.width


def mask_pdf(data, filename, results):
    """A copy of the document with personal data hidden. Returns (PDF bytes, report)."""
    doc = P.open_document(data, filename)
    report = {"hidden": [], "not_found": [], "scans_replaced": []}
    for r in results:
        page = doc[r["page"] - 1]
        found = find(r.get("final_text", "") + "\n" + "\n".join(x["text"] for x in r.get("running", [])))
        if not found:
            continue
        has_text_layer = r["type"] in ("text", "table", "mixed")
        if has_text_layer:
            missing = []
            for f in found:
                rects = page.search_for(f["value"])
                if not rects and " " in f["value"]:
                    rects = page.search_for(f["value"].replace(" ", ""))
                for rect in rects:
                    page.add_redact_annot(rect, fill=(0, 0, 0))
                (report["hidden"] if rects else missing).append(f)
            if missing and r.get("ocr") and r["ocr"].get("lines") and not r["ocr"].get("tilt_fixed_deg") \
                    and not r["ocr"].get("turned_deg"):
                # on a mixed page the value may be inside a picture: the OCR read the whole page as one picture, so
                # its boxes are the page's own positions times the picture's zoom (if the picture was not cut)
                zoom = _zoom(r["ocr"], page)
                still = []
                for f in missing:
                    boxes = _boxes_in_lines(f["value"], r["ocr"]["lines"])
                    if boxes and zoom:
                        for b in boxes:
                            page.add_redact_annot(pymupdf.Rect(*b) / zoom, fill=(0, 0, 0))
                        report["hidden"].append(f)
                    else:
                        still.append(f)
                missing = still
            report["not_found"] += [dict(f, page=r["page"]) for f in missing]
            page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_PIXELS, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                                  text=pymupdf.PDF_REDACT_TEXT_REMOVE)
        elif r.get("ocr") and r["ocr"].get("_cleaned_png"):
            # the straightened grey picture if it was kept (same pixels as the cleaned one): on a photo the
            # black-and-white clean-up can turn a shadow solid black
            pix = pymupdf.Pixmap(r["ocr"].get("_gray_jpg") or r["ocr"]["_cleaned_png"])
            hits = []
            for f in found:
                boxes = _boxes_in_lines(f["value"], r["ocr"]["lines"])
                (report["hidden"] if boxes else report["not_found"]).append(dict(f, page=r["page"]))
                hits += boxes
            if not hits:
                continue
            pic = pymupdf.open()   # draw the boxes on the cleaned scan, then put it in place of the page
            pp = pic.new_page(width=pix.width, height=pix.height)
            pp.insert_image(pp.rect, pixmap=pix)
            for b in hits:
                pp.draw_rect(pymupdf.Rect(*b), color=None, fill=(0, 0, 0))
            flat = pp.get_pixmap(dpi=72)            # one flat picture: the values are gone from it, not covered
            page.add_redact_annot(page.rect, fill=(1, 1, 1))   # the old page content goes completely
            page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_REMOVE,
                                  graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED,
                                  text=pymupdf.PDF_REDACT_TEXT_REMOVE)
            page.insert_image(page.rect, pixmap=flat, keep_proportion=True)
            report["scans_replaced"].append(r["page"])
        else:
            report["not_found"] += [dict(f, page=r["page"]) for f in found]
    return doc.tobytes(garbage=3, deflate=True), report


def main():
    from learning import Learner
    path = Path(sys.argv[1]) if Path(sys.argv[1]).exists() else ROOT / "samples" / sys.argv[1]
    data = path.read_bytes()
    results = P.process_pages(list(P.open_document(data, path.name)), learner=Learner(), workers=P.READ_WORKERS)
    pdf, report = mask_pdf(data, path.name, results)
    out = ROOT / "output" / "masked" / f"{path.stem}_masked.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pdf)
    print(f"Saved {out}")
    for f in report["hidden"]:
        print(f"  hidden: {f['kind']:<20} {hidden(f['value'])}")
    for f in report["not_found"]:
        print(f"  NOT hidden (place not found, check by hand): p{f.get('page')} {f['kind']}")
    if report["scans_replaced"]:
        print(f"  scanned page(s) {report['scans_replaced']}: replaced by the cleaned-up scan with the values blacked out")


if __name__ == "__main__":
    main()
