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

Scanned pages and photos are kept as they are for now: writing onto a picture is step 7b.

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
            skipped.append(f"“{p['text'][:40]}…”: read from a picture (writing on pictures is step 7b)")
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
        if r["type"] in ("scanned", "image", "blank", "error") or r["signals"].get("garbled_share", 0) > 0.05:
            why = {"blank": "blank page", "error": "the page could not be read"}.get(
                r["type"], "text on a picture (writing on pictures is step 7b)")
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
