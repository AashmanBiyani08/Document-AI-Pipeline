"""
rebuild.py - step 7: put the translation back into the document, in the original layout.

Pages with real text (text, table and mixed pages whose letters are stored in the PDF):
  1. Where   - every translated part knows the lines it came from, and every line knows its box on the page
               (pipeline.py keeps it). The original letters' size, colour and boldness are read from the PDF.
  2. Remove  - the original letters in that box are removed (a PDF "redaction" that removes text only): pictures,
               table lines and coloured backgrounds stay exactly as they were.
  3. Write   - the translation is written into the same box (PyMuPDF insert_htmlbox, which joins Hindi and Tamil
               letters correctly and picks a font that has them). A table row keeps each cell in its own place: when
               the translation has the same lines as the original, each line goes back to its own spot. Running text
               is re-wrapped inside its paragraph's box.
  4. Fit     - a longer translation first uses the free space to the right and below (up to the next text), then
               the font is made smaller until it fits. Shrunk a lot (below half size) -> noted, so a person can look.
Parts that need no translation (numbers, codes, text already in that language) are not touched at all, so they stay
exactly as in the original. A translation that lost a number ("Page 1 of 4" -> "first page of 4") is not written:
that line stays in the original language and is listed. Repeating headers and footers are translated too.
Known limit: Hindi and Tamil written this way look right, but text copied out of the new PDF can come out garbled
(the same font problem as some original Indian PDFs, see pipeline.garbled_share).

Scanned pages and photos (step 7b): the page becomes the straightened picture the OCR read. Each changed line is
painted over with the paper's own shade (sampled just around it) and the translation is written in its place, in the
text's own shade and about the original letter height, as real text that can be selected. Lines read by the local AI
have no position and stay as they are; so do amounts, dates and IDs, as on digital pages.

From the terminal (needs the local AI, see local_ai.py):
    python src/rebuild.py sample_02.pdf --to hi     -> output/translated/sample_02_hi.pdf
"""

import html
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GOOD_SCALE = 0.99    # the translation fits in the original box at full size: use that box (else look for room)
SMALL_SCALE = 0.5    # below half the original size: noted for a person to check
GAP = 2              # points kept free between a widened box and the next text
PROSE_FILL = 0.75    # lines of running text reach at least 75% of the paragraph's width (except the last line)
PROSE_WORDS = 5      # ... and hold at least 5 words (or 12 Chinese characters): "Bill to: Brightwave Logistics" over
PROSE_CJK = 12       #     "Date: 14-10-2026" is two separate lines, not one sentence wrapped
LINE_HEIGHT = 1.4    # a one-line box gets at least 1.4 x the font size in height (its letters' box is tighter)
ENDS = ".।。!?！？"     # a full stop the AI adds to a heading or label that had none is taken off


# ------------------------------------------------------------------ 1. where the text is, and how it looks

def page_lines(page):
    """Every line of text on the page with its box and style: [{"text", "bbox", "size", "color", "bold", "serif"}]."""
    out = []
    for b in page.get_text("dict", sort=True)["blocks"]:
        for ln in b.get("lines", []):
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if not spans:
                continue
            weight = [len(s["text"].strip()) for s in spans]
            main = spans[weight.index(max(weight))]
            out.append({"text": "".join(s["text"] for s in ln["spans"]).strip(), "bbox": pymupdf.Rect(ln["bbox"]),
                        "flat": abs(ln["dir"][1]) < 0.01 and ln["dir"][0] > 0,   # written left to right, not slanted
                        "size": statistics.median_low([round(s["size"], 1) for s in spans for _ in s["text"].strip()]),
                        "color": Counter(s["color"] for s in spans for _ in s["text"].strip()).most_common(1)[0][0],
                        "bold": bool(main["flags"] & 16) or "bold" in main["font"].lower(),
                        "serif": bool(re.search(r"(?i)times|serif|roman|georgia|charis", main["font"]))
                        and "sans" not in main["font"].lower()})
    return out


def lines_in(box, lines):
    """The page's lines whose middle lies inside a part's box, top to bottom then left to right."""
    box = pymupdf.Rect(box) + (-1, -1, 1, 1)  # the box was rounded to whole points
    return [ln for ln in lines if box.contains(pymupdf.Point((ln["bbox"].x0 + ln["bbox"].x1) / 2,
                                                              (ln["bbox"].y0 + ln["bbox"].y1) / 2))]


def style_of(lines):
    """The look of most letters in these lines: size, colour, bold, serif."""
    if not lines:
        return {"size": 10, "color": 0, "bold": False, "serif": False}
    def most(key):  # weighted by the number of letters, so a long line counts more than a short label
        return Counter(
            v for ln in lines for v in [ln[key]] * len(ln["text"])).most_common(1)[0][0]
    return {"size": statistics.median_low([ln["size"] for ln in lines for _ in ln["text"]]),
            "color": most("color"), "bold": most("bold"), "serif": most("serif")}


def is_prose(lines):
    """Running text: several lines stacked one under the other, all but the last filling most of the width."""
    if len(lines) < 2:
        return False
    tops = sorted(lines, key=lambda ln: ln["bbox"].y0)
    if any(b["bbox"].y0 < a["bbox"].y1 - 1 for a, b in zip(tops, tops[1:])):  # two lines side by side: a table row
        return False
    width = max(ln["bbox"].x1 for ln in lines) - min(ln["bbox"].x0 for ln in lines)
    return all(ln["bbox"].width >= PROSE_FILL * width and long_line(ln["text"]) for ln in tops[:-1])


def long_line(text):
    return len(text.split()) >= PROSE_WORDS or sum(P.script_of(c) == "Chinese" for c in text) >= PROSE_CJK


def tidy(translation, original):
    """Take off a full stop the AI added to a heading or label that had none."""
    t = translation.strip()
    if t and t[-1] in ENDS and original.strip() and original.strip()[-1] not in ENDS:
        t = t[:-1].rstrip()
    return t


def tall_enough(rect, style):
    """A one-line box as tall as a line of this font needs (the letters' own box is tighter)."""
    need = LINE_HEIGHT * style["size"]
    if rect.height >= need:
        return rect
    extra = need - rect.height
    return pymupdf.Rect(rect.x0, rect.y0 - extra * 0.3, rect.x1, rect.y1 + extra * 0.7)


# ------------------------------------------------------------------ 2. room to grow, and fitting

def walls(page):
    """Drawn lines a translation must not cross when it grows: table borders, rules under headings.
    Each straight horizontal or vertical stroke (also the four sides of a drawn rectangle) becomes a thin box."""
    out = []

    def stroke(a, b):
        if abs(a.x - b.x) < 1 or abs(a.y - b.y) < 1:
            out.append(pymupdf.Rect(min(a.x, b.x) - 0.5, min(a.y, b.y) - 0.5, max(a.x, b.x) + 0.5, max(a.y, b.y) + 0.5))

    for path in page.get_drawings():
        for item in path["items"]:
            if item[0] == "l":
                stroke(item[1], item[2])
            elif item[0] == "re":
                r = item[1]
                for a, b in ((r.tl, r.tr), (r.bl, r.br), (r.tl, r.bl), (r.tr, r.br)):
                    stroke(a, b)
    return out


def room(rect, others, page_rect, margin):
    """The rect widened to the right and downwards into free space, up to the next text (or the page margin)."""
    right = page_rect.x1 - margin
    bottom = page_rect.y1 - margin
    for o in others:
        if o.y0 < rect.y1 - 1 and o.y1 > rect.y0 + 1 and o.x0 >= rect.x1 - 1:   # beside it, to the right
            right = min(right, o.x0 - GAP)
        if o.x0 < rect.x1 - 1 and o.x1 > rect.x0 + 1 and o.y0 >= rect.y1 - 1:   # under it
            bottom = min(bottom, o.y0 - GAP)
    return pymupdf.Rect(rect.x0, rect.y0, max(rect.x1, right), max(rect.y1, bottom))


def css_of(style, scale=1.0, center=False):
    c = style["color"]
    return ("* {margin: 0; padding: 0; line-height: 1.15; "
            f"font-family: {'serif' if style['serif'] else 'sans-serif'}; font-size: {style['size'] * scale:.2f}pt; "
            f"color: #{c:06x}; font-weight: {'bold' if style['bold'] else 'normal'};"
            f"{' text-align: center;' if center else ''}}}")


def fit(text, rect, style, scratch, center=False):
    """How big the text can be in this rect: the scale (1 = original size) PyMuPDF would use. Measured on a scratch
    page, so nothing is written yet."""
    scratch_page = scratch.new_page(width=max(rect.x1, 50) + 10, height=max(rect.y1, 50) + 10)
    try:
        spare, scale = scratch_page.insert_htmlbox(rect, text, css=css_of(style, center=center))
    finally:
        scratch.delete_page(-1)
    return scale if spare >= 0 else 0.0


def as_html(text, wrap):
    """wrap: running text, so line breaks become spaces and the text is re-wrapped to the box."""
    if wrap:
        return html.escape(" ".join(text.split()))
    return "<br>".join(html.escape(ln.strip()) for ln in text.splitlines() if ln.strip())


# ------------------------------------------------------------------ 3. one page

def no_words(text):
    import translate as T
    return T.nothing_to_translate(text)


def plan_page(page, result, translation, translator=None, target=None):
    """What to write where on this page: jobs [(rect, html, style, center, *original lines)], and what was skipped.
    With a translator, lines that are not running text (table rows, forms, addresses) and the repeating
    header/footer lines are translated one line at a time, so each goes back to its own spot."""
    lines = page_lines(page)
    jobs, skipped, by_line = [], [], []    # by_line: original lines still to translate one by one
    segs = result.get("segments", [])

    def where(original, boxes):
        if not boxes or any(b is None for b in boxes):
            skipped.append(f"“{original[:40]}…”: no position kept (read the file again)")
            return []
        mine = list({id(ln): ln for b in boxes for ln in lines_in(b, lines)}.values())
        if not mine:
            skipped.append(f"“{original[:40]}…”: its letters were not found on the page")
        if any(not ln["flat"] for ln in mine):   # a slanted watermark, a stamp, a side label: left as it is
            skipped.append(f"“{original[:40]}…”: slanted or vertical text, left as it is")
            return []
        return mine

    def whole(text, original, mine):
        rect = pymupdf.Rect(mine[0]["bbox"])
        for ln in mine[1:]:
            rect |= ln["bbox"]
        center = (len(mine) == 1 and rect.width < 0.8 * page.rect.width
                  and abs((rect.x0 + rect.x1) / 2 - page.rect.width / 2) < 3)
        wrap = len(mine) == 1 or is_prose(mine) or len(text.splitlines()) != len(original.splitlines())
        style = style_of(mine)
        if len(mine) == 1:
            rect, text = tall_enough(rect, style), tidy(text, original)
        jobs.append((rect, as_html(text, wrap), style, center, *mine))

    def one_line(text, ln):
        text = tidy(text, ln["text"])
        if text and text != ln["text"].strip() and not no_words(ln["text"]):
            style = style_of([ln])
            jobs.append((tall_enough(ln["bbox"], style), html.escape(text), style, False, ln))

    for p in translation["parts"] if translation else []:
        if p["translation"] is None or p["translation"].strip() == p["text"].strip():
            continue  # kept as it is: nothing to change on the page
        if p.get("flag") and "number" in p["flag"]:   # amounts, dates and IDs must never change on the page
            skipped.append(f"“{p['text'][:40]}…”: left in the original language ({p['flag']})")
            continue
        if any(segs[i]["source"] != "PDF text" for i in p["segments"]):
            skipped.append(f"“{p['text'][:40]}…”: inside a picture on a digital page, left as it is")
            continue
        mine = where(p["text"], [segs[i].get("bbox") for i in p["segments"]])
        if not mine:
            continue
        if len(mine) == 1 or is_prose(mine):
            whole(p["translation"], p["text"], mine)
        elif translator and p["how"] != "corrected by a person":
            by_line += [ln for ln in mine if not no_words(ln["text"])]
        elif len(p["translation"].splitlines()) == len(mine):
            for ln, t in zip(mine, p["translation"].splitlines()):
                one_line(t, ln)
        else:
            whole(p["translation"], p["text"], mine)
    for run in result.get("running", []) if translator else []:
        by_line += [ln for ln in where(run["text"], [run.get("bbox")]) if not no_words(ln["text"])]
    if by_line:
        texts = list(dict.fromkeys(ln["text"] for ln in by_line))
        done = translator.translate_page({"segments": [{"text": t, "source": "PDF text"} for t in texts],
                                          "languages": result.get("languages", [])}, target)
        said = {}
        for q in done["parts"]:
            if q.get("flag") and "number" in q["flag"]:
                skipped.append(f"“{q['text'][:40]}…”: left in the original language ({q['flag']})")
            else:
                said[q["text"]] = q["translation"]
        for ln in by_line:
            one_line(said.get(ln["text"], ln["text"]), ln)
    return jobs, skipped, lines


def write_page(page, jobs, lines, scratch):
    """Remove the original letters of every changed part, then write the translations. Returns notes."""
    notes = []
    changing = [j for j in jobs if j[0] is not None]
    if not changing:
        return notes
    for rect, _, _, _, *mine in changing:
        for ln in mine:   # redact each original line's own box: neighbours stay untouched
            page.add_redact_annot(ln["bbox"], fill=False)
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                          text=pymupdf.PDF_REDACT_TEXT_REMOVE)
    margin = max(18.0, min((ln["bbox"].x0 for ln in lines), default=36.0) - 1)
    drawn = walls(page)
    for rect, text, style, center, *mine in changing:
        own = {id(ln) for ln in mine}
        others = [ln["bbox"] for ln in lines if id(ln) not in own and not ln["bbox"].intersects(rect)]
        others += [w for w in drawn if not w.intersects(rect)]
        target = pymupdf.Rect(rect)
        if center:
            half = min(rect.x0, page.rect.width - rect.x1) - margin
            target = pymupdf.Rect(rect.x0 - max(0, half), rect.y0, rect.x1 + max(0, half), rect.y1)
        scale = fit(text, target, style, scratch, center)
        if scale < GOOD_SCALE:
            wider = room(target, others, page.rect, margin)
            if wider != target:
                wider_scale = fit(text, wider, style, scratch, center)
                if wider_scale > scale:
                    target, scale = wider, wider_scale
        spare, used = page.insert_htmlbox(target, text, css=css_of(style, center=center))
        if spare < 0 or used < SMALL_SCALE:
            plain = re.sub(r"<[^>]+>", " ", html.unescape(text))
            notes.append(f"“{plain.strip()[:40]}…”: much longer than the original, written at {used:.0%} of the "
                         "original size - check it by eye")
    return notes


# ------------------------------------------------------------------ 3b. a scanned page or a photo (step 7b)

INK_CONTRAST = 60    # text darker than the paper by less than this (0-255) is not trusted as the ink colour
ROW_TO_FONT = 1.2    # an OCR row box is about 1.2 x the font size high (letters with tails, plus a little room)


def _scan_rows(r):
    """Each OCR segment's place in the cleaned picture's pixels: {segment index: (row box, [(piece text, piece box)])}
    (a row's pieces are what OCR read apart on that row, e.g. a table's cells). Segments are matched to the OCR rows
    by their text, so older saved results (no boxes in their segments) work too."""
    by_text = {}   # text -> its rows in reading order: a line printed twice is matched to its own copy
    for row in P.rows_of((r.get("ocr") or {}).get("lines") or []):
        box = P.row_box(row)
        if box:
            pieces = [(ln["text"], ln["box"]) for ln in row if ln.get("box") and ln["box"][2] > ln["box"][0]]
            by_text.setdefault("  ".join(ln["text"] for ln in row), []).append((box, pieces))
    out = {}
    for i, sg in enumerate(r.get("segments", [])):
        if sg.get("source") != "PDF text" and by_text.get(sg["text"]):
            out[i] = by_text[sg["text"]].pop(0)
    return out


def _paper_and_ink(gray, box):
    """The paper's grey around a box (median of a thin ring outside it) and the text's grey inside it (its darkest
    tenth), as 0xRRGGBB colours. Text too close to the paper's shade is written dark grey instead."""
    import numpy as np
    h, w = gray.shape
    x0, y0, x1, y1 = (int(v) for v in box)
    pad = max(3, (y1 - y0) // 4)
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
    outer = gray[Y0:Y1, X0:X1].astype(int)
    inner = gray[max(0, y0):min(h, y1), max(0, x0):min(w, x1)].astype(int)
    mask = np.ones(outer.shape, bool)
    mask[max(0, y0) - Y0:min(h, y1) - Y0, max(0, x0) - X0:min(w, x1) - X0] = False
    paper = int(np.median(outer[mask])) if mask.any() else 255
    ink = int(np.percentile(inner, 10)) if inner.size else 0
    if paper - ink < INK_CONTRAST:
        ink = 40
    return paper * 0x010101, ink * 0x010101


def rebuild_scan(page, result, translation, scratch, translator=None, target=None):
    """Write the translation onto a scanned page or photo: on the straightened picture the OCR read, each changed
    line is painted over with the paper's own shade and the translation is written in its place (as real text, so
    it can be selected and searched). A row that OCR read in separate pieces (a table row, a form line) is translated
    piece by piece with the translator, so each cell stays in its own place and numbers stay untouched. The picture
    then replaces the page. Returns (parts written, skipped, notes)."""
    import statistics

    import cv2
    import numpy as np
    ocr = result.get("ocr") or {}
    picture = ocr.get("_gray_jpg") or ocr.get("_cleaned_png")
    if not picture:
        return 0, ["no picture of the page was kept (run the file again)"], []
    gray = cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_GRAYSCALE)
    rows = _scan_rows(result)
    jobs, pieces, skipped, notes = [], [], [], []   # jobs: (text, [boxes], original); pieces: (text, box)
    for p in translation["parts"] if translation else []:
        if p["translation"] is None or p["translation"].strip() == p["text"].strip():
            continue
        mine = [rows.get(i) for i in p["segments"]]
        if not mine or any(m is None for m in mine):
            skipped.append(f"“{p['text'][:40]}…”: no position on the picture (read by the local AI)")
            continue
        if translator and len(mine) == 1 and len(mine[0][1]) > 1 and p["how"] != "corrected by a person":
            pieces += [pc for pc in mine[0][1] if not no_words(pc[0])]   # a table row: cell by cell
            continue
        if p.get("flag") and "number" in p["flag"]:
            skipped.append(f"“{p['text'][:40]}…”: left in the original language ({p['flag']})")
            continue
        jobs.append((p["translation"], [m[0] for m in mine], p["text"]))
    if pieces:
        texts = list(dict.fromkeys(t for t, _ in pieces))
        done = translator.translate_page({"segments": [{"text": t, "source": "PDF text"} for t in texts],
                                          "languages": result.get("languages", [])}, target)
        said = {}
        for q in done["parts"]:
            if q.get("flag") and "number" in q["flag"]:
                skipped.append(f"“{q['text'][:40]}…”: left in the original language ({q['flag']})")
            elif q["translation"] and q["translation"].strip() != q["text"].strip():
                said[q["text"]] = q["translation"]
        jobs += [(said[t], [b], t) for t, b in pieces if t in said]
    if not jobs:
        return 0, skipped, notes

    pic = pymupdf.open()
    pp = pic.new_page(width=gray.shape[1], height=gray.shape[0])   # 1 picture pixel = 1 point on this page
    pp.insert_image(pp.rect, stream=picture)
    all_boxes = [pymupdf.Rect(b) for b, _ in rows.values()]
    body = statistics.median(b.height for b in all_boxes)   # the usual line height on this page
    looks = []
    for text, mine, _ in jobs:   # first paint over every changed line, so no translation is drawn under a later cover
        colours = [_paper_and_ink(gray, b) for b in mine]
        for b, (paper, _) in zip(mine, colours):
            pp.draw_rect(pymupdf.Rect(b) + (-2, -2, 2, 2), color=None, fill=[((paper >> 16) & 255) / 255] * 3)
        h = statistics.median(b[3] - b[1] for b in mine)
        h = body if abs(h - body) <= 0.3 * body else h   # ordinary lines share one size; headings keep their own
        looks.append({"size": max(6.0, h / ROW_TO_FONT), "color": min(c[1] for c in colours), "serif": False,
                      "bold": False})
    for (text, mine, original), style in zip(jobs, looks):
        rect = pymupdf.Rect(mine[0])
        for b in mine[1:]:
            rect |= b
        wrap = len(mine) == 1 or len(text.splitlines()) != len(mine)
        html_text = as_html(tidy(text, original) if len(mine) == 1 else text, wrap)
        if len(mine) == 1:
            rect = tall_enough(rect, style)
        own = {tuple(b) for b in mine}
        others = [b for b in all_boxes if tuple(b) not in own and not b.intersects(rect)]
        target, scale = rect, fit(html_text, rect, style, scratch)
        if scale < GOOD_SCALE:
            wider = room(rect, others, pp.rect, 6.0)
            if wider != rect:
                wider_scale = fit(html_text, wider, style, scratch)
                if wider_scale > scale:
                    target, scale = wider, wider_scale
        spare, used = pp.insert_htmlbox(target, html_text, css=css_of(style))
        if spare < 0 or used < SMALL_SCALE:
            notes.append(f"“{text.strip()[:40]}…”: much longer than the original, written at {used:.0%} of the "
                         "original size - check it by eye")
    # the old page content goes completely, and the picture page (with real text on it) takes its place
    page.add_redact_annot(page.rect, fill=(1, 1, 1))
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_REMOVE,
                          graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED, text=pymupdf.PDF_REDACT_TEXT_REMOVE)
    page.show_pdf_page(page.rect, pic, 0, keep_proportion=True)
    return len(jobs), skipped, notes


# ------------------------------------------------------------------ 4. the whole document

def rebuild(data, filename, results, translations, translator=None, target=None):
    """data: the original file; results: pipeline.process_pages results; translations: {page number: the page's
    translate.Translator.translate_page result}. translator + target: lets table rows, forms and the repeating
    header/footer be translated line by line (better layout); without them the page translations are used as they
    are. Returns (bytes of the translated PDF, report)."""
    doc = P.open_document(data, filename)
    scratch = pymupdf.open()
    report = {"pages_rebuilt": 0, "parts_written": 0, "kept_pages": [], "skipped": [], "notes": []}
    for r in results:
        page = doc[r["page"] - 1]
        tr = translations.get(r["page"])
        if r["type"] in ("scanned", "image"):   # the whole page is a picture: step 7b
            written, skipped, notes = rebuild_scan(page, r, tr, scratch, translator, target)
            if not written:
                report["kept_pages"].append(f"page {r['page']}: kept as it is (nothing on the picture to change)")
            report["parts_written"] += written
            report["pages_rebuilt"] += bool(written)
            report["skipped"] += [f"page {r['page']}: {s_}" for s_ in skipped]
            report["notes"] += [f"page {r['page']}: {n_}" for n_ in notes]
            continue
        if r["type"] in ("blank", "error") or r["signals"].get("garbled_share", 0) > 0.05:
            why = {"blank": "blank page", "error": "the page could not be read"}.get(
                r["type"], "its letters are stored garbled in the PDF")
            report["kept_pages"].append(f"page {r['page']}: kept as it is ({why})")
            continue
        if page.rotation:
            report["kept_pages"].append(f"page {r['page']}: kept as it is (the page is turned in the PDF)")
            continue
        jobs, skipped, lines = plan_page(page, r, tr, translator, target)
        notes = write_page(page, jobs, lines, scratch)
        report["parts_written"] += len(jobs)
        report["pages_rebuilt"] += bool(jobs)
        report["skipped"] += [f"page {r['page']}: {s}" for s in skipped]
        report["notes"] += [f"page {r['page']}: {n}" for n in notes]
    return doc.tobytes(garbage=3, deflate=True), report


def main():
    import argparse
    import translate as T
    from learning import Learner
    ap = argparse.ArgumentParser(description="Translate a document and rebuild it in its original layout.")
    ap.add_argument("file", help="a sample name (sample_02.pdf) or a path")
    ap.add_argument("--to", default="en", choices=T.TARGETS)
    a = ap.parse_args()
    path = Path(a.file) if Path(a.file).exists() else ROOT / "samples" / a.file
    data = path.read_bytes()
    results = P.process_pages(list(P.open_document(data, path.name)), learner=Learner(), workers=P.READ_WORKERS)
    tr = T.Translator()
    translations = {r["page"]: tr.translate_page(r, a.to) for r in results}
    pdf, report = rebuild(data, path.name, results, translations, tr, a.to)
    out = ROOT / "output" / "translated" / f"{path.stem}_{a.to}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pdf)
    print(f"Saved {out}: {report['parts_written']} part(s) written on {report['pages_rebuilt']} page(s)")
    for line in report["kept_pages"] + report["skipped"] + report["notes"]:
        print("  " + line)


if __name__ == "__main__":
    main()
