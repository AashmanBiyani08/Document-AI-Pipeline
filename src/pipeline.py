"""
pipeline.py - the document pipeline (VERSION below changes whenever results change).

  1. INTAKE     open a PDF or image, one page at a time (an image = 1 page, a multi-page TIFF = 1 page per frame);
                a file that can't be read (damaged, empty, password-protected) gets a plain message, not a crash
  2. SORT       measure each page and label it: text / table / scanned / mixed / image / blank
  3. EXTRACT    text & tables straight from the PDF where real text exists (exact, instant, free)
                scanned / photo / garbled pages -> OpenCV clean-up -> the OCR LADDER:
                   a. Tesseract      (fast, ~1-2 s)           - most pages stop here
                   b. PaddleOCR      (AI, ~3-7 s)             - only if Tesseract is unsure
                   c. IndicOCR       (Hindi handwriting AI, per line; optional, on this computer) and
                      TrOCR          (English handwriting AI, per line) - only lines PaddleOCR is still unsure about
                   d. local AI       (Qwen3-VL, free, on this computer) - only if switched on and still unsure
                   e. flag for a person
  4. CONFIDENCE every result carries a score; unsure pages are flagged
  5. LANGUAGE   language of every text block
  8. OUTPUT     one "final text" per page (with where each line came from) + JSON

  + learning: fixes people make are remembered and applied next time (see learning.py)
Step 6 (translate) is in translate.py. Step 7 (rebuild the translated document in its layout) comes in Phase 3.
"""

import os
import re
import threading
import time
import unicodedata
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager

import cv2
import numpy as np
import pymupdf

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

VERSION = "1.10"  # bump when results change, so cached results from older code are not reused

# Ladder settings (chosen from src/benchmark.py results - see notes/decision_log.md)
TESSERACT_GOOD_ENOUGH = 85     # page confidence at/above this -> stop after Tesseract ...
MIN_COVER = 0.8                # ... and only if its lines cover at least this share of the page's writing (80%)
PADDLE_LINE_GOOD = 0.80        # PaddleOCR line score below this -> try the handwriting model
REVIEW_BELOW = 75              # final page confidence below this -> flag for a person
AI_READ_CONF = 80              # a page read by the local AI (which gives no score of its own) - flagged separately
HINDI_READER = "IndicOCR (Hindi handwriting)"
LINE_MARGIN = 0.22             # paper left around a line for it, as a share of the line's height (decision log)
PADDLE_MAX_SIDE = 1800         # PaddleOCR reads a smaller picture: ~5x faster, same accuracy in tests
READ_WORKERS = 4               # pages read at the same time (threads) by the app on a computer (decision log)
BLANK_INK = 0.005              # a scanned page of plain paper with less ink than this (0.5%) may be an empty sheet;
                               # PaddleOCR takes one look before it is called blank (a title line alone is ~0.1-0.3%)
GARBLED_PAGE = 0.05            # more than 5% of a page's Hindi/Tamil words garbled -> its stored text is not used: OCR
PHOTO_INK = 0.25               # a picture with few words that is at least a quarter dark (ink) is a photo or graphic;
                               # paper with writing is far lighter: test set documents <= 10% (a dense table), photos 66%

# ------------------------------------------------------------------ 1. INTAKE

class DocumentError(ValueError):
    """A file that can't be read, with the reason in plain words (shown to the person instead of a crash)."""


def open_document(data: bytes, filename: str) -> pymupdf.Document:
    """Open a PDF or a picture; a picture becomes a PDF (one page per frame). Raises DocumentError when the file
    can't be read."""
    if not data:
        raise DocumentError("The file is empty (0 bytes).")
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else None
    try:
        doc = pymupdf.open(stream=data, filetype=ext)
    except Exception as e:  # noqa: BLE001  damaged, cut short, or not really a PDF or a picture
        raise DocumentError("The file can't be opened as a PDF or a picture: it may be damaged, cut short, or "
                            f"another kind of file with a .{ext} name ({type(e).__name__}).") from e
    if doc.needs_pass and not doc.authenticate(""):  # "" opens PDFs locked only against editing, not reading
        raise DocumentError("The PDF is protected by a password. Open it, save a copy without the password, and "
                            "use that copy.")
    if not doc.is_pdf:
        try:
            doc = pymupdf.open("pdf", doc.convert_to_pdf())
        except Exception as e:  # noqa: BLE001
            raise DocumentError(f"The picture can't be read ({type(e).__name__}).") from e
    if doc.page_count == 0:
        raise DocumentError("The file has no pages.")
    return doc


def page_image(page, max_side=3500, dpi=300):
    """Render a page as a grayscale picture (numpy array)."""
    zoom = min(dpi / 72, max_side / max(page.rect.width, page.rect.height))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csGRAY)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()


def png_bytes(gray):
    return cv2.imencode(".png", gray)[1].tobytes()


def jpg_bytes(gray, quality=80):
    """A small copy of a grey picture, for showing it (not for reading it): about a tenth of the PNG size."""
    return cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


# ------------------------------------------------------------------ 2. SORT

SCRIPTS = {"Devanagari": (0x0900, 0x097F), "Tamil": (0x0B80, 0x0BFF), "Chinese": (0x4E00, 0x9FFF)}


def script_of(ch):
    cp = ord(ch)
    for name, (lo, hi) in SCRIPTS.items():
        if lo <= cp <= hi:
            return name
    if ch.isalpha() and cp < 0x0250:
        return "Latin"
    return None


def garbled_word(word):
    """None for a word with no Indian-script letters; else True if it mixes in letters from another alphabet or
    private symbols (a broken text layer: the PDF's font maps some letters to wrong characters)."""
    scripts = {script_of(c) for c in word} - {None}
    if not scripts & {"Devanagari", "Tamil"}:
        return None
    return any(0x00A0 <= ord(c) <= 0x02FF or 0xE000 <= ord(c) <= 0xF8FF for c in word) or "Latin" in scripts


def garbled_share(text):
    """Share of Indian-script words that mix in letters from another alphabet (broken text layer)."""
    marks = [g for g in map(garbled_word, text.split()) if g is not None]
    return sum(marks) / len(marks) if len(marks) >= 5 else 0.0


def image_cover(page):
    r = page.rect
    grid = np.zeros((int(r.height) + 1, int(r.width) + 1), dtype=bool)
    for info in page.get_image_info():
        b = pymupdf.Rect(info["bbox"]) & r
        if not b.is_empty:
            grid[int(b.y0 - r.y0):int(b.y1 - r.y0), int(b.x0 - r.x0):int(b.x1 - r.x0)] = True
    return float(grid.mean())


def measure(page):
    """The numbers the page is sorted by. "chars" counts only letters a reader can see: a scanner's own OCR layer
    (letters drawn invisible over the picture) is counted apart as "hidden_chars". "drawings" (drawn shapes) is
    counted only on a page with no letters and no pictures, where it is the one sign of writing (text as outlines)."""
    text = page.get_text()
    # PyMuPDF's table finder: its layout check (pymupdf_layout, installed with PyMuPDF 2.2) marks where tables are, and
    # only tables there are kept; a table's cells come from its ruling lines, or from where its words sit if it has none
    tables = [t for t in page.find_tables().tables if t.row_count >= 2 and t.col_count >= 2]
    hidden = sum(1 for span in page.get_texttrace() if span["type"] == 3 or span["opacity"] == 0
                 for ch in span["chars"] if not chr(ch[0]).isspace()) if text.strip() else 0
    signals = {"chars": sum(1 for c in text if not c.isspace()) - hidden, "image_cover": round(image_cover(page), 3),
               "tables": len(tables), "garbled_share": round(garbled_share(text), 3)}
    if hidden:
        signals["hidden_chars"] = hidden
    if signals["chars"] == 0 and signals["image_cover"] < 0.01:
        signals["drawings"] = len(page.get_cdrawings())
    return signals, tables


def sort_page(m):
    """Hand-written rules. learning.py can replace them with a model trained on corrections."""
    if m["chars"] == 0 and m["image_cover"] < 0.01:
        return "blank", "no text and no pictures"
    if m["chars"] < 20 and m["image_cover"] >= 0.8 or m["chars"] == 0:   # no letters: whatever it says is in a picture
        return "scanned", f"almost no text ({m['chars']} chars) and {m['image_cover']:.0%} covered by a picture"
    if m["image_cover"] >= 0.2:
        return "mixed", f"real text ({m['chars']} chars) plus pictures covering {m['image_cover']:.0%}"
    if m["tables"]:  # (found with or without ruling lines: see measure)
        return "table", f"{m['tables']} table(s) found: text set out in rows and columns"
    return "text", f"{m['chars']} chars of real text, no pictures, no table"


def check_sort(signals, page_type, reason):
    """What a sorter (the rules or a learned one) can't see in its four numbers, checked after it:
    - no letters and no pictures, but drawn shapes: text drawn as outlines (print-ready files, some forms) looks empty
      to a PDF reader, so OCR reads the page (on a page of only lines or a frame it finds nothing: blank);
    - no letters at all: whatever the page says is in its pictures, so it is read like a scan;
    - invisible letters over the picture (a scanner's own OCR layer): an unchecked guess with no confidence score,
      so the page is read again with OCR (the hidden letters are not counted as text)."""
    if signals["chars"] == 0:
        if page_type == "blank" and signals.get("drawings"):
            page_type, reason = "scanned", (f"no letters and no pictures, but {signals['drawings']} drawn shape(s): "
                                            "maybe text drawn as outlines -> read with OCR")
        elif page_type not in ("blank", "scanned"):
            page_type, reason = "scanned", (f"no letters; pictures cover {signals['image_cover']:.0%} of the page -> "
                                            "read with OCR")
    if signals.get("hidden_chars") and page_type == "scanned":
        reason += (f"; its {signals['hidden_chars']} stored letters are invisible (a scanner's own OCR layer, never "
                   "checked) -> read again with OCR")
    return page_type, reason


# ------------------------------------------------------------------ 3. EXTRACT (digital)

def extract_blocks(page, tables=()):
    """The page's text blocks: text, where it sits (bbox, in points), its language and its letter size (size: the size
    most of its letters are printed in, in points)."""
    tp = page.get_textpage()
    sizes = {}
    for b in page.get_text("dict", textpage=tp)["blocks"]:
        letters = Counter()
        for line in b.get("lines", []):
            for span in line["spans"]:
                letters[round(span["size"], 1)] += len(span["text"].strip())
        if letters:
            sizes[tuple(round(v) for v in b["bbox"])] = letters.most_common(1)[0][0]
    blocks = []
    for x0, y0, x1, y1, text, _, kind in page.get_text("blocks", textpage=tp, sort=True):
        text = text.strip()
        if kind == 0 and text:
            bbox = [round(v) for v in (x0, y0, x1, y1)]
            blocks.append({"text": text, "bbox": bbox, "language": detect_language(text), "size": sizes.get(tuple(bbox))})
    return reading_order(blocks, [t.bbox for t in tables])


MIN_GUTTER = 6  # points: the narrowest empty strip between two columns


def _gaps(spans, smallest):
    """The empty stretches between spans (start, end) on one axis, at least `smallest` wide: [(start, end)]."""
    out, end = [], None
    for a, b in sorted(spans):
        if end is not None and a - end >= smallest:
            out.append((end, a))
        end = b if end is None else max(end, b)
    return out


def reading_order(blocks, table_boxes=()):
    """Text blocks in the order a person reads them. The PDF's own order goes line by line across the whole page,
    which mixes two columns. Here the page is cut into bands at every empty horizontal strip; bands one under the
    other that share an empty vertical strip (a gutter) belong together, and if both sides of that gutter are
    columns of running text (at least 2 blocks each, most of them several lines long), the left column is read
    before the right one. Labels and values of a form, or short table cells, stay row by row. Blocks inside a ruled
    table are kept together, in their own order."""
    items, grouped = [], {}
    for i, b in enumerate(blocks):
        cx, cy = (b["bbox"][0] + b["bbox"][2]) / 2, (b["bbox"][1] + b["bbox"][3]) / 2
        t = next((i for i, (x0, y0, x1, y1) in enumerate(table_boxes) if x0 <= cx <= x1 and y0 <= cy <= y1), None)
        if t is None:
            items.append({"i": i, "bbox": b["bbox"], "blocks": [b], "lines": b["text"].count("\n") + 1})
        elif t in grouped:
            grouped[t]["blocks"].append(b)
        else:
            grouped[t] = {"i": i, "bbox": [round(v) for v in table_boxes[t]], "blocks": [b], "lines": 1}
            items.append(grouped[t])
    ordered, split = _order(items)
    return [b for item in ordered for b in item["blocks"]] if split else blocks


def _text_columns(left, right):
    """Both sides of a gutter are columns of running text: at least 2 blocks each, most of them several lines."""
    return all(len(side) >= 2 and sum(it["lines"] >= 2 for it in side) * 2 >= len(side) for side in (left, right))


def _ocr_columns(left, right):
    """The same for OCR lines (one item per line): each side has at least 4 lines, covers at least 30% of the width,
    and its lines mostly fill it, as running text does (a receipt's narrow price column does not)."""
    width = max(it["bbox"][2] for it in right) - min(it["bbox"][0] for it in left)

    def column(side):
        x0, x1 = min(it["bbox"][0] for it in side), max(it["bbox"][2] for it in side)
        widths = sorted(it["bbox"][2] - it["bbox"][0] for it in side)
        return len(side) >= 4 and x1 - x0 >= 0.3 * width and widths[len(widths) // 2] >= 0.5 * (x1 - x0)
    return column(left) and column(right)


def _order(items, columns=_text_columns, min_gutter=MIN_GUTTER):
    """(items in reading order, whether two columns were found). Without columns the order stays as it was."""
    items = sorted(items, key=lambda it: it["i"])
    if len(items) < 4:
        return items, False
    by_y = sorted(items, key=lambda it: (it["bbox"][1], it["bbox"][0]))
    cuts = _gaps([(it["bbox"][1], it["bbox"][3]) for it in by_y], 0.01)
    bands = [[it for it in by_y if a <= it["bbox"][1] < b] for a, b in
             zip([-1e9] + [c[1] for c in cuts], [c[1] for c in cuts] + [1e9])]
    regions = []  # [items, gutter]: neighbouring bands that share a gutter
    for band in filter(None, bands):
        gutters = _gaps([(it["bbox"][0], it["bbox"][2]) for it in band], min_gutter)
        if regions and regions[-1][1]:
            shared = [(max(a, c), min(b, d)) for a, b in [regions[-1][1]] for c, d in gutters
                      if min(b, d) - max(a, c) >= min_gutter]
            if shared:
                regions[-1][0] += band
                regions[-1][1] = shared[0]
                continue
        regions.append([band, gutters[0] if len(gutters) == 1 else None])
    out, split = [], False
    for region, gutter in regions:
        if gutter:
            left = [it for it in region if it["bbox"][2] <= gutter[0]]
            right = [it for it in region if it["bbox"][0] >= gutter[1]]
            if left and right and columns(left, right):
                out += _order(left, columns, min_gutter)[0] + _order(right, columns, min_gutter)[0]
                split = True
                continue
        out += sorted(region, key=lambda it: it["i"])
    return (out if split else items), split


def extract_tables(tables, page=None):
    """Each table as rows of cell texts. With the page given, a cell whose text has broken words (see
    garbled_word) is read again from a picture of just that cell; "reread" counts those cells."""
    out = []
    for t in tables:
        rows, reread = [[c or "" for c in row] for row in t.extract()], 0
        for r, row in enumerate(t.rows if page is not None else []):
            for c, box in enumerate(row.cells):
                if box and r < len(rows) and c < len(rows[r]) and any(map(garbled_word, rows[r][c].split())):
                    text = read_cell(page, box, rows[r][c])
                    if text:
                        rows[r][c], reread = text, reread + 1
        out.append({"bbox": [round(v) for v in t.bbox], "rows": rows, "reread": reread})
    return out


def read_cell(page, box, old):
    """OCR (Tesseract) of one table cell, drawn from the PDF at 300 DPI. None if it gives nothing clean."""
    pix = page.get_pixmap(clip=pymupdf.Rect(box), dpi=300, colorspace=pymupdf.csGRAY)
    gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.stride)[:, :pix.width]
    bw = cv2.copyMakeBorder(clean_scan(gray), 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)
    scripts = {script_of(ch) for ch in old}
    lang = "tam" if "Tamil" in scripts else "hin"
    text = " ".join(ln["text"] for ln in tesseract_lines(bw, lang, psm=6)).strip()
    return text if text and not any(map(garbled_word, text.split())) else None


# ------------------------------------------------------------------ 3. EXTRACT (scanned): clean-up

def clean_scan(gray):
    """Remove specks (median blur), then pure black-and-white (Otsu picks the cut-off)."""
    return cv2.threshold(cv2.medianBlur(gray, 3), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def find_tilt(bw):
    """Turn in small steps; where text rows line up best, the row pattern is sharpest."""
    ink = 255 - bw
    small = cv2.resize(ink, (800, max(1, int(800 * ink.shape[0] / ink.shape[1]))))
    h, w = small.shape

    def sharpness(a):
        turned = cv2.warpAffine(small, cv2.getRotationMatrix2D((w / 2, h / 2), a, 1), (w, h))
        rows = turned.sum(axis=1).astype(float)
        return ((rows[1:] - rows[:-1]) ** 2).sum()
    rough = max(np.arange(-10, 10.01, 0.5), key=sharpness)
    return float(max(np.arange(rough - 0.5, rough + 0.51, 0.05), key=sharpness))


def rotate(img, angle):
    h, w = img.shape
    return cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0), (w, h),
                          flags=cv2.INTER_LINEAR, borderValue=255)


OSD_SCRIPT_TO_LANG = {"Devanagari": "hin", "Tamil": "tam", "Han": "chi_sim", "HanS": "chi_sim", "Latin": "eng"}
LANG_NAMES = {"eng": "English", "hin": "Hindi", "tam": "Tamil", "chi_sim": "Chinese"}


def orientation(bw):
    import pytesseract
    try:
        osd = pytesseract.image_to_osd(bw, output_type=pytesseract.Output.DICT)
        return osd["rotate"], osd["script"], osd["orientation_conf"]
    except Exception:  # noqa: BLE001  (too little text to decide)
        return 0, None, 0.0


def find_paper(gray):
    """Phone photo of a document lying on a table: cut the (light) paper out of the (darker) background.
    Normal scans fill the whole frame, so nothing happens to them. Returns (picture, was_cut)."""
    scale = 800 / max(gray.shape)
    small = cv2.GaussianBlur(cv2.resize(gray, None, fx=scale, fy=scale), (9, 9), 0)
    _, mask = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return gray, False
    c = max(contours, key=cv2.contourArea)
    share = cv2.contourArea(c) / mask.size
    (_, _), (rw, rh), _ = cv2.minAreaRect(c)
    rectangular = cv2.contourArea(c) / max(1.0, rw * rh)
    x, y, w, h = cv2.boundingRect(c)
    H, W = mask.shape
    edges = sum([x <= 0.02 * W, y <= 0.02 * H, x + w >= 0.98 * W, y + h >= 0.98 * H])
    if not (0.08 <= share <= 0.85 and rectangular >= 0.85 and edges <= 1):
        return gray, False
    paper = np.zeros_like(mask)
    cv2.drawContours(paper, [c], -1, 255, -1)
    paper = cv2.resize(paper, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
    out = gray.copy()
    out[paper == 0] = 255  # paint the table/background white
    m = 10
    x0, y0 = max(0, int((x - m) / scale)), max(0, int((y - m) / scale))
    x1, y1 = min(gray.shape[1], int((x + w + m) / scale)), min(gray.shape[0], int((y + h + m) / scale))
    return out[y0:y1, x0:x1].copy(), True


def ink_share(gray):
    """Share of the page that is dark ink. Specks are smoothed away first; grey paper and scanner grain don't count."""
    return float((cv2.medianBlur(gray, 3) < 160).mean())


def plain_paper(gray):
    """True when the page is one even paper tone with at most a few marks on it, not a pale picture."""
    lo, hi = np.percentile(cv2.medianBlur(gray, 5), [2, 98])
    return hi - lo < 40


def prepare(page, paper=None):
    """Cut out the paper (photos), clean the picture, turn it upright, straighten the tilt. page: a PDF page, or
    its picture from page_image(). paper: (gray, cut) from an earlier call, to skip cutting it out (and the
    blank check) a second time."""
    gray, cut = paper or find_paper(page if isinstance(page, np.ndarray) else page_image(page))
    ink = ink_share(gray)
    if paper is None and ink < BLANK_INK and plain_paper(gray):  # maybe an empty sheet: ocr_page checks it
        return {"gray": gray, "paper_cut": cut, "ink": ink, "maybe_blank": True}
    bw = clean_scan(gray)
    turn, script, osd_conf = orientation(bw)
    if turn in (90, 180, 270) and osd_conf >= 2:
        k = {90: 3, 180: 2, 270: 1}[turn]
        gray, bw = np.rot90(gray, k).copy(), np.rot90(bw, k).copy()
    else:
        turn = 0
    tilt = find_tilt(bw)
    gray = rotate(gray, tilt)
    return {"gray": gray, "bw": clean_scan(gray), "turn": turn, "tilt": -tilt, "script": script, "osd_conf": osd_conf,
            "paper_cut": cut, "ink": ink, "maybe_blank": False}


# ------------------------------------------------------------------ 3. the OCR engines (each returns lines)

_MODELS = {}  # OCR models are slow to load, so keep them after the first use
_MODEL_LOCKS, _LOCKS_GUARD, _WAITS = {}, threading.Lock(), threading.local()


@contextmanager
def using_model(name):
    """Take a model's lock: reading threads take turns with the one copy (it can't read two pages at once).
    The time spent waiting for it is noted (waited()), so waiting doesn't count as time spent on a page."""
    with _LOCKS_GUARD:
        lock = _MODEL_LOCKS.setdefault(name, threading.Lock())
    t = time.time()
    with lock:
        _WAITS.seconds = waited() + time.time() - t
        yield


def waited():
    """Seconds this thread has spent waiting for a shared reader so far."""
    return getattr(_WAITS, "seconds", 0.0)


# Seconds Tesseract may take on one page (real time, so a busy computer reaches it sooner). On a page it can't read,
# Tesseract grinds and still fails: on sample_09's very poor scan (page 1) it took 15.5 s for 12% of the writing,
# a page PaddleOCR reads 91% right. Measured 11 Dec in the final test (4 pages at a time, nothing else running):
# normal pages took at most 4.8 s. The limit was 6 s: in a test run made while the computer was also reading and
# translating other files, it stopped Tesseract on a page it reads 99.8% right (bundle page 15), and PaddleOCR then
# read that page 51% right. 12 s is 2.5x the slowest normal page.
TESSERACT_TIMEOUT = 12
_STOPPED = threading.local()   # .flag: this thread's last Tesseract run was stopped by the time limit


def tesseract_lines(bw, lang, psm):
    import pytesseract
    try:
        d = pytesseract.image_to_data(bw, lang=lang if lang == "eng" else f"{lang}+eng", config=f"--psm {psm}",
                                      output_type=pytesseract.Output.DICT, timeout=TESSERACT_TIMEOUT)
    except RuntimeError:  # took too long -> treat as "unsure", the ladder moves on
        _STOPPED.flag = True
        return []
    lines = {}
    for i, word in enumerate(d["text"]):
        if word.strip() and float(d["conf"][i]) >= 0:
            key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
            ln = lines.setdefault(key, {"words": [], "confs": [], "box": [1e9, 1e9, 0, 0], "word_boxes": []})
            ln["words"].append(word)
            ln["confs"].append(float(d["conf"][i]))
            wb = [d["left"][i], d["top"][i], d["left"][i] + d["width"][i], d["top"][i] + d["height"][i]]
            ln["word_boxes"].append(wb)
            b = ln["box"]
            b[0], b[1], b[2], b[3] = min(b[0], wb[0]), min(b[1], wb[1]), max(b[2], wb[2]), max(b[3], wb[3])
    # word_boxes: where each word sits (a ruled table in the scan puts words into its cells by position)
    return [{"text": " ".join(v["words"]), "conf": float(np.mean(v["confs"])), "source": "Tesseract",
             "box": v["box"], "word_boxes": v["word_boxes"]} for v in lines.values()]


def run_tesseract(bw, lang):
    """Normal page layout first; if unsure, 'sparse' mode (better for forms, invoices, receipts)."""
    lines = tesseract_lines(bw, lang, psm=3)
    # second try only if it was close; below 50% the page is too hard for Tesseract anyway
    if 50 <= page_conf(lines) < TESSERACT_GOOD_ENOUGH:
        sparse = tesseract_lines(bw, lang, psm=11)
        if page_conf(sparse) > page_conf(lines):
            lines = sparse
    return lines


PADDLE_REC = {"eng": "PP-OCRv6_small_rec", "chi_sim": "PP-OCRv6_small_rec",
              "hin": "devanagari_PP-OCRv5_mobile_rec", "tam": "ta_PP-OCRv5_mobile_rec"}


def run_paddle(gray, lang):
    from paddleocr import PaddleOCR
    rec = PADDLE_REC.get(lang, "PP-OCRv6_small_rec")
    scale = min(1.0, PADDLE_MAX_SIDE / max(gray.shape))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    with using_model(rec):
        if rec not in _MODELS:
            # enable_mkldnn=False: on Intel/AMD Linux servers (e.g. the online demo) Paddle's oneDNN speed-up crashes
            # with these models ("ConvertPirAttribute2RuntimeAttribute not support"); Apple chips never use it
            _MODELS[rec] = PaddleOCR(text_detection_model_name="PP-OCRv6_small_det", text_recognition_model_name=rec,
                                     use_doc_orientation_classify=False, use_doc_unwarping=False,
                                     use_textline_orientation=False, enable_mkldnn=False)
        res = _MODELS[rec].predict(cv2.cvtColor(small, cv2.COLOR_GRAY2BGR))[0]
    lines = []
    for poly, text, score in zip(res["rec_polys"], res["rec_texts"], res["rec_scores"]):
        if text.strip():
            x0, y0 = poly.min(0) / scale
            x1, y1 = poly.max(0) / scale
            lines.append({"text": text, "conf": 100 * float(score), "source": "PaddleOCR",
                          "box": [int(x0), int(y0), int(x1), int(y1)]})
    return lines


def trocr_available():
    """The handwriting model needs PyTorch + transformers, which the online demo leaves out (memory limit)."""
    import importlib.util
    return all(importlib.util.find_spec(m) for m in ("torch", "transformers"))


def run_trocr(gray, line):
    """Handwriting model on one line crop. Returns (text, confidence 0-100)."""
    import torch
    from PIL import Image
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    name = "microsoft/trocr-small-handwritten"
    x0, y0, x1, y1 = line["box"]
    crop = gray[max(0, y0 - 8):y1 + 8, max(0, x0 - 8):x1 + 8]
    with using_model(name):
        if name not in _MODELS:
            _MODELS[name] = (TrOCRProcessor.from_pretrained(name), VisionEncoderDecoderModel.from_pretrained(name).eval())
        proc, model = _MODELS[name]
        pixels = proc(images=Image.fromarray(crop).convert("RGB"), return_tensors="pt").pixel_values
        with torch.no_grad():
            out = model.generate(pixels, max_new_tokens=48, output_scores=True, return_dict_in_generate=True)
    text = proc.batch_decode(out.sequences, skip_special_tokens=True)[0].strip()
    probs = [torch.softmax(s, -1).max().item() for s in out.scores]
    return text, 100 * float(np.mean(probs)) if probs else 0.0


def reread_hindi(gray, weak, lang):
    """Read a page's unsure lines again with the Hindi handwriting model (IndicOCR, see local_ai.py). A new reading is
    kept by the same rule as TrOCR's: when it is surer than PaddleOCR's by more than 5 points. On a page that was read
    as English only a Hindi reading is kept; the other lines are left for TrOCR. Returns how many lines improved."""
    import local_ai
    better = 0
    for ln in weak:
        x0, y0, x1, y1 = (int(v) for v in ln["box"])
        if y1 - y0 > 1.5 * (x1 - x0):   # writing that runs up the page's edge: the model reads level lines
            continue
        pad = max(8, int(LINE_MARGIN * (y1 - y0)))
        crop = gray[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
        with using_model(local_ai.HANDWRITING_MODEL):
            text, conf = local_ai.read_line(png_bytes(crop))
        if text and conf > ln["conf"] + 5 and (lang == "hin" or any(script_of(c) == "Devanagari" for c in text)):
            # it writes fluent words even where it misreads them, so its lines always stay "check it"
            ln.update(text=text, conf=min(conf, AI_READ_CONF - 1), source=HINDI_READER)
            better += 1
    return better


def page_conf(lines):
    """Page confidence = average line confidence, weighted by line length."""
    if not lines:
        return 0.0
    w = np.array([max(1, len(ln["text"])) for ln in lines], dtype=float)
    return float(np.average([ln["conf"] for ln in lines], weights=w))


def writing_mask(bw, max_side=1600):
    """The page's writing as a yes/no picture (made smaller, for speed): dark ink without table rulings, frames
    and specks. Returns (mask, scale)."""
    s = min(1.0, max_side / max(bw.shape))
    small = cv2.resize(bw, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else bw
    ink = (small < 128).astype(np.uint8)
    h, w = ink.shape
    rules = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, w // 20), 1)))
    rules |= cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, h // 20))))
    ink[rules > 0] = 0
    return cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0, s


def coverage(lines, bw):
    """Share of the page's writing (0-1) inside the boxes of the lines a reader found. A reader can be sure of
    the few lines it read and still skip most of the page, e.g. a table it took for a picture (~20 ms)."""
    ink, s = writing_mask(bw)
    total = int(ink.sum())
    if not total:
        return 1.0
    inside = np.zeros_like(ink)
    for ln in lines:
        x0, y0, x1, y1 = (int(v * s) for v in ln["box"])
        inside[max(0, y0 - 4):y1 + 4, max(0, x0 - 4):x1 + 4] = True
    return float((ink & inside).sum() / total)


def sort_lines(lines):
    """Reading order: group pieces that sit on the same row (e.g. a form label and the handwritten answer
    next to it, or a receipt item and its price), rows top to bottom, pieces left to right. On a page with two
    columns of running text (see reading_order), the left column is read before the right one."""
    lines = sorted(lines, key=lambda x: ((x["box"][1] + x["box"][3]) / 2, x["box"][0]))
    if lines:
        width = max(x["box"][2] for x in lines) - min(x["box"][0] for x in lines)
        ordered, split = _order([{"i": i, "bbox": ln["box"], "blocks": [ln], "lines": 1} for i, ln in enumerate(lines)],
                                _ocr_columns, max(MIN_GUTTER, 0.015 * width))
        if split:
            lines = [it["blocks"][0] for it in ordered]
    rows = []
    for ln in lines:
        middle = (ln["box"][1] + ln["box"][3]) / 2
        if rows and min(x["box"][1] for x in rows[-1]) <= middle <= max(x["box"][3] for x in rows[-1]):
            rows[-1].append(ln)
        else:
            rows.append([ln])
    out = []
    for i, row in enumerate(rows):
        for ln in sorted(row, key=lambda x: x["box"][0]):
            ln["row"] = i
            out.append(ln)
    return out


def image_quality(prep):
    """How messy is the picture? Used by the learned router to guess if Tesseract will cope."""
    gray, bw = prep["gray"], prep["bw"]
    small = cv2.resize(gray, (600, max(1, int(600 * gray.shape[0] / gray.shape[1]))))
    _, _, stats, _ = cv2.connectedComponentsWithStats(255 - bw, connectivity=8)
    specks = float((stats[1:, cv2.CC_STAT_AREA] < 12).sum()) / (bw.size / 1e6)  # tiny dots per megapixel
    return {"specks_per_mpx": round(specks, 1), "ink": round(float((bw < 128).mean()), 4),
            "sharpness": round(float(cv2.Laplacian(small, cv2.CV_64F).var()), 1),
            "contrast": round(float(small.std()), 1)}


def rows_of(lines):
    """Group lines by row (set by sort_lines): [(row lines), ...] in reading order."""
    rows = {}
    for i, ln in enumerate(lines):
        rows.setdefault(ln.get("row", f"r{i}"), []).append(ln)
    return list(rows.values())


def lines_text(lines):
    return "\n".join("  ".join(ln["text"] for ln in row) for row in rows_of(lines))


# ------------------------------------------------------------------ 3. EXTRACT (scanned): ruled tables

RULE_SHARE = 0.5   # a ruling line runs along at least half of its table; shorter strokes are underlines or letters


def _rule_positions(profile, need):
    """Centres of the runs of positions where the profile reaches `need` (a ruling line is a few pixels thick)."""
    on = np.flatnonzero(profile >= need)
    if not len(on):
        return []
    return [int(run.mean()) for run in np.split(on, np.flatnonzero(np.diff(on) > 1) + 1)]


def _rules(bw):
    """The long straight strokes of a cleaned scan, kept with a long thin opening: (horizontal, vertical) pictures."""
    ink = 255 - bw
    h, w = ink.shape
    hor = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, w // 20), 1)))
    ver = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, h // 40))))
    return hor, ver


def find_grids(bw, rules=None):
    """Ruled tables in a cleaned scan (black writing on white paper): where horizontal and vertical rules meet in
    one block, that block is a table. Returns [(xs, ys)]: the x positions of each table's vertical rules and the y
    positions of its horizontal rules."""
    hor, ver = rules or _rules(bw)
    h, w = bw.shape
    _, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(cv2.bitwise_or(hor, ver), np.ones((5, 5), np.uint8)))
    grids = []
    for x, y, bw_, bh, _ in stats[1:]:
        if bw_ < 0.2 * w or bh < 0.03 * h:
            continue
        ys = _rule_positions(hor[y:y + bh, x:x + bw_].sum(axis=1) / 255, RULE_SHARE * bw_)
        xs = _rule_positions(ver[y:y + bh, x:x + bw_].sum(axis=0) / 255, RULE_SHARE * bh)
        if len(xs) >= 3 and len(ys) >= 3:  # at least 2 rows and 2 columns
            grids.append(([x + v for v in xs], [y + v for v in ys]))
    return grids


def _placed(lines):
    """(text, box) of every word the OCR placed (Tesseract keeps a box per word), else of every line piece
    (PaddleOCR finds each cell's writing as its own piece). Lines without a position (read by the AI) are left out."""
    for ln in lines:
        words = ln["text"].split()
        if ln.get("word_boxes") and len(ln["word_boxes"]) == len(words):
            yield from zip(words, ln["word_boxes"])
        elif ln.get("box") and ln["box"][2] > ln["box"][0] and ln["box"][3] > ln["box"][1]:
            yield ln["text"], ln["box"]


# An amount can't have two decimal points: in "90.964.81" (groups of 3 digits, then 2 decimals) the earlier dots are
# thousands commas that OCR read as dots on a faded copy. Dates (10.12.2026) and versions don't fit the pattern
# (an IP address only if its last parts have 3, 3 and 2 digits: 10.100.200.30).
TWO_POINTS = re.compile(r"(?<![\d.,])\d{1,3}(?:\.\d{3})+\.\d{2}(?![\d.,])")
SPECK = re.compile(r"(?<!\S)·+(?=\S)")  # a middle dot stuck to the start of a word: a speck read as "·"


def tidy_ocr_text(text):
    """OCR text with impossible numbers and specks put right (the number of words never changes, so word positions
    stay valid). Returns (text, how many fixes)."""
    text, a = SPECK.subn("", text)
    text, b = TWO_POINTS.subn(lambda m: m.group().replace(".", ",", m.group().count(".") - 1), text)
    return text, a + b


CELL_MARK = 0.3  # a mark at least this share of a cell's inside height is writing (specks and dots are smaller)


def _cell_of(box, xs, ys):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    i = next((k for k in range(len(ys) - 1) if ys[k] <= cy < ys[k + 1]), None)
    j = next((k for k in range(len(xs) - 1) if xs[k] <= cx < xs[k + 1]), None)
    return None if i is None or j is None else (i, j)


def _without_rules(bw, rules):
    """The cleaned scan with the table rules painted white (their blurred edges too)."""
    out = bw.copy()
    out[cv2.dilate(cv2.bitwise_or(*rules), np.ones((5, 5), np.uint8)) > 0] = 255
    return out


def _marked(clean, xs, ys, cells):
    """Of the given cells, those holding writing: inside the cell (away from its edges), a mark at least CELL_MARK
    as tall as the cell's inside."""
    out = set()
    for i, j in cells:
        x0, x1, y0, y1 = xs[j], xs[j + 1], ys[i], ys[i + 1]
        m = max(2, (y1 - y0) // 8)
        inside = (clean[y0 + m:y1 - m, x0 + m:x1 - m] < 128).astype(np.uint8)
        if inside.size:
            _, _, stats, _ = cv2.connectedComponentsWithStats(inside)
            if any(st[3] >= CELL_MARK * inside.shape[0] for st in stats[1:]):
                out.add((i, j))
    return out


def scan_tables(bw, lines, lang=None):
    """Each ruled table of a scan as rows of cell texts: the words the OCR read are put into the grid's cells by
    where their middle sits, top to bottom and left to right inside a cell. "box": where the table is, in pixels.
    With lang (a Tesseract language): cells that hold writing but got no word (a reader can take a ruled box for a
    picture and skip it) are read again by Tesseract, on the table with its rules erased. Returns (tables, the lines
    read again: to add to the page's text)."""
    rules = _rules(bw)
    placed = list(_placed(lines))
    tables, extra, clean = [], [], None
    for xs, ys in find_grids(bw, rules):
        cells = {}
        for text, box in placed:
            c = _cell_of(box, xs, ys)
            if c:
                cells.setdefault(c, []).append((box[1], box[0], text))
        filled = 0
        if lang:
            clean = _without_rules(bw, rules) if clean is None else clean
            missed = _marked(clean, xs, ys, [(i, j) for i in range(len(ys) - 1) for j in range(len(xs) - 1)
                                             if (i, j) not in cells])
            if missed:
                x0, y0 = int(xs[0]), int(ys[0])   # plain numbers: the results are saved as JSON
                for ln in tesseract_lines(clean[ys[0]:ys[-1], xs[0]:xs[-1]], lang, psm=6):
                    got = {}
                    for word, (a, b, c_, d) in zip(ln["text"].split(), ln["word_boxes"]):
                        box = [a + x0, b + y0, c_ + x0, d + y0]
                        c = _cell_of(box, xs, ys)
                        if c in missed:
                            got.setdefault(c, []).append((word, box))
                    for c, ws in got.items():
                        boxes = [b for _, b in ws]
                        extra.append({"text": " ".join(w for w, _ in ws), "conf": ln["conf"], "source": "Tesseract",
                                      "box": [min(b[0] for b in boxes), min(b[1] for b in boxes),
                                              max(b[2] for b in boxes), max(b[3] for b in boxes)],
                                      "word_boxes": boxes})
                        cells.setdefault(c, []).extend((b[1], b[0], w) for w, b in ws)
                filled = len([c for c in missed if c in cells])
        if cells:
            rows = [[" ".join(t for _, _, t in sorted(cells.get((i, j), []))) for j in range(len(xs) - 1)]
                    for i in range(len(ys) - 1)]
            tables.append({"bbox": None, "box": [int(xs[0]), int(ys[0]), int(xs[-1]), int(ys[-1])], "rows": rows, "reread": filled,
                           "from": "scan"})
    return tables, extra


def ocr_page(page, mode="Auto", lang="auto", ai_reread=False, learner=None):
    """The OCR ladder. mode: 'Auto' (ladder), 'Tesseract', 'PaddleOCR'. ai_reread: let the local AI re-read
    the page if the ladder is still unsure."""
    timings, steps = {}, []
    t = time.time()
    prep = prepare(page)
    if prep["maybe_blank"]:
        # Very little ink on plain paper. PaddleOCR's text finder ignores specks and scanner grain, so if it finds no
        # writing the page is an empty sheet: skip the rest (Tesseract would read specks as letters, and the local AI
        # would spend ~40 s on nothing). If it finds a title, a signature or a page number, read the page in full.
        timings["clean + straighten"] = time.time() - t
        t, w = time.time(), waited()
        try:
            found = run_paddle(prep["gray"], "eng" if lang == "auto" else lang)
        except Exception:  # noqa: BLE001  can't check here: read the page the normal way
            found = None
        timings["PaddleOCR"] = time.time() - t - (waited() - w)
        if found == []:
            return {"mode": mode, "ocr_language": "-", "lines": [], "ai_read": False, "text": "", "confidence": 0.0,
                    "words": 0, "blank": True, "quality": {"ink": round(prep["ink"], 4)},
                    "steps": [f"almost no ink on the page ({prep['ink']:.2%}) and PaddleOCR found no writing: "
                              "an empty sheet"],
                    "tilt_fixed_deg": 0.0, "turned_deg": 0, "timings": {k: round(v, 2) for k, v in timings.items()},
                    "_cleaned_png": png_bytes(prep["gray"])}
        steps.append(f"very little ink ({prep['ink']:.2%}), but PaddleOCR found writing: read the page in full")
        t = time.time()
        prep = prepare(page, (prep["gray"], prep["paper_cut"]))
    quality = image_quality(prep)
    timings["clean + straighten"] = timings.get("clean + straighten", 0) + time.time() - t
    if prep["paper_cut"]:
        steps.append("cut the document out of the photo background")
    if lang == "auto":
        lang = OSD_SCRIPT_TO_LANG.get(prep["script"], "eng") if prep["script"] else "eng"

    lines, cover, outcome, paddle_cover = [], 1.0, None, None
    if mode == "Auto" and learner and learner.skip_tesseract(quality):
        steps.append("router skipped Tesseract (learned: pages this messy need PaddleOCR)")
    elif mode in ("Auto", "Tesseract"):
        t, _STOPPED.flag = time.time(), False
        lines = run_tesseract(prep["bw"], lang)
        cover = coverage(lines, prep["bw"])
        timings["Tesseract"] = time.time() - t
        steps.append(f"Tesseract stopped after {TESSERACT_TIMEOUT} s (no reading)" if _STOPPED.flag and not lines else
                     f"Tesseract {page_conf(lines):.0f}%" +
                     (f", but its lines cover only {cover:.0%} of the writing" if lines and cover < MIN_COVER else ""))
        outcome = (quality, page_conf(lines), cover >= MIN_COVER)  # for the router; recorded by process_page
    tesseract_ok = page_conf(lines) >= TESSERACT_GOOD_ENOUGH and cover >= MIN_COVER
    if mode == "PaddleOCR" or (mode == "Auto" and not tesseract_ok):
        t, w = time.time(), waited()
        try:
            paddle = run_paddle(prep["gray"], lang)
        except Exception as e:  # noqa: BLE001  an AI reader failing must never break the page
            paddle = None
            steps.append(f"PaddleOCR could not run here ({type(e).__name__}), kept Tesseract's reading")
        timings["PaddleOCR"] = timings.get("PaddleOCR", 0) + time.time() - t - (waited() - w)
        if paddle is not None:
            paddle_cover = coverage(paddle, prep["bw"])
            steps.append(f"PaddleOCR {page_conf(paddle):.0f}%")
            # PaddleOCR wins when it is surer, or when Tesseract left writing out that PaddleOCR (sure enough) read
            if mode == "PaddleOCR" or page_conf(paddle) >= page_conf(lines) or (
                    cover < MIN_COVER and page_conf(paddle) >= REVIEW_BELOW and paddle_cover > cover + 0.1):
                lines = paddle
    if mode == "Auto" and lang in ("hin", "eng") and lines and lines[0]["source"] == "PaddleOCR":
        weak = [ln for ln in lines if ln["conf"] < 100 * PADDLE_LINE_GOOD]
        import local_ai
        if weak and local_ai.status(local_ai.HANDWRITING_MODEL)[0]:
            t, w = time.time(), waited()
            try:
                steps.append(f"IndicOCR re-read {len(weak)} weak line(s), kept {reread_hindi(prep['gray'], weak, lang)}")
            except Exception as e:  # noqa: BLE001
                steps.append(f"the Hindi handwriting model could not run ({type(e).__name__}), kept PaddleOCR's reading")
            timings["IndicOCR"] = time.time() - t - (waited() - w)
    if mode == "Auto" and lang == "eng" and lines and any(ln["source"] == "PaddleOCR" for ln in lines):
        weak = [ln for ln in lines if ln["conf"] < 100 * PADDLE_LINE_GOOD and ln["source"] == "PaddleOCR"]
        if weak and not trocr_available():
            steps.append(f"{len(weak)} unsure line(s) kept as PaddleOCR read them (handwriting model not installed here)")
        elif weak:
            t, w = time.time(), waited()
            better = 0
            try:
                for ln in weak:
                    text, conf = run_trocr(prep["gray"], ln)
                    if text and conf > ln["conf"] + 5:
                        ln.update(text=text, conf=conf, source="TrOCR (handwriting)")
                        better += 1
                steps.append(f"TrOCR re-read {len(weak)} weak line(s), improved {better}")
            except Exception as e:  # noqa: BLE001
                steps.append(f"handwriting model could not run here ({type(e).__name__}), kept PaddleOCR's reading")
            timings["TrOCR"] = time.time() - t - (waited() - w)

    lines = sort_lines(lines)
    conf = page_conf(lines)
    if lines and lines[0]["source"] == "Tesseract" and cover < MIN_COVER and (
            paddle_cover is None or paddle_cover > cover + 0.1):
        # writing was left unread (or nothing could check it): the page must not look sure
        conf = min(conf, 100 * cover)
        steps.append(f"only {cover:.0%} of the writing was read: check by hand")
    ai_read = False
    if ai_reread and conf < REVIEW_BELOW:
        import local_ai
        if local_ai.status(local_ai.ASSISTANT_MODEL)[0]:
            t = time.time()
            ai_text = local_ai.read_page(png_bytes(prep["gray"]))
            timings["Local AI"] = time.time() - t
            if ai_text:
                # The AI gives no confidence score of its own: AI_READ_CONF marks "read by AI", and the page
                # gets its own "check by hand" note (process_page)
                lines = [{"text": ln, "conf": AI_READ_CONF, "source": "Local AI (Qwen3-VL)", "box": [0, 0, 0, 0],
                          "row": i} for i, ln in enumerate(x for x in ai_text.splitlines() if x.strip())]
                conf, ai_read = AI_READ_CONF, True
                steps.append("the local AI (Qwen3-VL) re-read the page")
            else:
                steps.append("the local AI could not help (kept the ladder's result)")

    tidied, example = 0, None
    for ln in lines if not ai_read else []:
        before = ln["text"]
        ln["text"], k = tidy_ocr_text(ln["text"])
        tidied += k
        if example is None and TWO_POINTS.search(before):   # one of this page's own numbers, to show what was done
            m = TWO_POINTS.search(before).group()
            example = f' ("{m}" -> "{m.replace(".", ",", m.count(".") - 1)}")'
    if tidied:
        steps.append(f"{tidied} speck(s) or number(s) with two decimal points put right{example or ''}")
    tables, extra = [], []
    if not ai_read:   # the AI's lines have no place on the page
        try:
            tables, extra = scan_tables(prep["bw"], lines, lang if mode in ("Auto", "Tesseract") else None)
        except Exception as e:  # noqa: BLE001  the table finder failing must never break the page
            steps.append(f"the table finder could not run here ({type(e).__name__})")
    for tb in tables:
        steps.append(f"a ruled table found ({len(tb['rows'])} rows x {len(tb['rows'][0])} columns): the words read "
                     "are put into its cells" + (f"; {tb['reread']} cell(s) the reading had skipped were read again "
                                                 "with the table's lines erased" if tb["reread"] else ""))
    if extra:
        lines = sort_lines(lines + extra)
        conf = min(conf, page_conf(lines))

    return {"mode": mode, "ocr_language": LANG_NAMES.get(lang, lang), "lines": lines, "ai_read": ai_read,
            "tables": tables, "size": [int(prep["bw"].shape[1]), int(prep["bw"].shape[0])],  # picture: width, height
            "text": lines_text(lines), "confidence": round(conf, 1),
            "words": sum(len(ln["text"].split()) for ln in lines), "steps": steps, "quality": quality,
            "tilt_fixed_deg": round(prep["tilt"], 2), "turned_deg": prep["turn"],
            "timings": {k: round(v, 2) for k, v in timings.items()}, "_cleaned_png": png_bytes(prep["bw"]),
            # the straightened grey picture (same size as the cleaned one, so the OCR boxes fit it too): on photos
            # the black-and-white clean-up can turn a shadow solid black, and PaddleOCR reads the grey one anyway
            "_gray_jpg": jpg_bytes(prep["gray"]), "_router_outcome": outcome}


# ------------------------------------------------------------------ 5. LANGUAGE

WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")  # letters only, inner ' or - allowed (don't, well-known)
EDGES = ".,;:!?()[]{}\"'“”‘’|/\\*•·-–—_"


def real_words(text):
    """The words that tell a text's language: letters only. Codes, numbers and e-mail addresses are left out, and so
    are abbreviations in capitals (GSTIN, PAN, II): a language detector takes them for words of some other language.
    Text written all in capitals keeps its words."""
    words = [w for w in (t.strip(EDGES) for t in text.split()) if WORD.fullmatch(w)]
    if any(c.islower() for c in text):
        return [w for w in words if not (len(w) > 1 and w.isupper())]
    return [w.lower() for w in words]


def detect_language(text):
    counts = {}
    for c in text:
        s = script_of(c)
        if s:
            counts[s] = counts.get(s, 0) + 1
    if not counts:
        return "-"
    top = max(counts, key=counts.get)
    if top != "Latin":
        code = {"Devanagari": "hi", "Tamil": "ta", "Chinese": "zh"}[top]
        return code + "+en" if counts.get("Latin", 0) > 0.3 * sum(counts.values()) else code
    words = real_words(text)
    if sum(len(w) for w in words) < 40:  # too few real words to tell (a label, an address, a line of codes)
        return "-"
    from langdetect import DetectorFactory, detect_langs
    DetectorFactory.seed = 0
    try:
        best = detect_langs(" ".join(words))[0]
        return best.lang if best.prob >= 0.85 else "-"
    except Exception:  # noqa: BLE001
        return "-"


def line_parts(text):
    """A Latin-letter line made of parts split by " / " (a heading or label given in several languages, "Product
    Sheet / Fiche produit / Ficha") is judged part by part; any other line as a whole."""
    parts = [p for p in re.split(r"\s+/\s+", text) if p.strip()]
    if len(parts) > 1 and not any(script_of(c) in SCRIPTS for c in text):
        return parts
    return [text]


def page_languages(segments):
    weights = {}
    for s in segments:
        for part in line_parts(s["text"]):
            for code in detect_language(part).split("+"):  # short Latin lines already come back as "-"
                if code != "-":
                    weights[code] = weights.get(code, 0) + len(part)
    if not weights:  # many short lines (receipts, forms): judge the page as a whole instead
        whole = "\n".join(s["text"] for s in segments)
        for code in detect_language(whole).split("+"):
            if code != "-":
                weights[code] = len(whole)
    total = sum(weights.values()) or 1
    return [c for c, w in sorted(weights.items(), key=lambda kv: -kv[1]) if w / total >= 0.1]


# ------------------------------------------------------------------ final text = one answer per page

def _norm_words(text):
    return set(unicodedata.normalize("NFKC", text).lower().split())


def final_segments(result):
    """Combine direct PDF text and OCR into one list of lines, each tagged with where it came from."""
    segs = []
    garbled = result["signals"]["garbled_share"] > GARBLED_PAGE
    if not garbled:
        segs += [{"text": b["text"], "source": "PDF text", "conf": 100.0, "bbox": b["bbox"],  # bbox: where it sits
                  "language": b.get("language"), "size": b.get("size")}                     # (step 7 writes there)
                 for b in result["blocks"]]
    if result["ocr"]:
        known = _norm_words(" ".join(s["text"] for s in segs))
        for row in rows_of(result["ocr"]["lines"]):
            text = "  ".join(ln["text"] for ln in row)
            words = _norm_words(text)
            if segs and words and len(words & known) / len(words) > 0.6:
                continue  # already read exactly from the PDF itself
            segs.append({"text": text, "source": " + ".join(dict.fromkeys(ln["source"] for ln in row)),
                         "conf": round(float(np.mean([ln["conf"] for ln in row])), 1), "box": row_box(row),
                         "language": detect_language(text)})
    return segs


def row_box(row):
    """The box around a row of OCR pieces, in the cleaned picture's pixels (step 7b writes there), or None when
    none of them has a position (lines read by the local AI)."""
    boxes = [ln["box"] for ln in row if ln.get("box") and ln["box"][2] > ln["box"][0] and ln["box"][3] > ln["box"][1]]
    if not boxes:
        return None
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


# ------------------------------------------------------------------ the whole chain for one page

def start_page(page, number, ocr_lang="auto", learner=None):
    """First part of a page: everything that uses the PDF library, which is not safe to use from several threads
    at once. Measures and sorts the page, reads its text and tables, and draws the picture for OCR.
    Returns (result so far, OCR job or None)."""
    signals, tables = measure(page)
    page_type, reason = check_sort(signals, *(learner.sort(signals) if learner else sort_page(signals)))
    result = {"page": number, "type": page_type, "reason": reason, "signals": signals,
              "page_size": [round(page.rect.width, 1), round(page.rect.height, 1)],
              "route": [], "blocks": [], "tables": [], "ocr": None, "flags": []}

    if page_type in ("text", "table", "mixed"):  # pages with real text: text and tables read straight from the PDF
        result["route"].append("PyMuPDF text")
        result["blocks"] = extract_blocks(page, tables)
        if tables:  # also on mixed pages (a picture next to a table): the table is exact text, not a picture
            result["route"].append("PyMuPDF tables")
            result["tables"] = extract_tables(tables, page)
            if sum(t["reread"] for t in result["tables"]):
                result["route"].append(f"{sum(t['reread'] for t in result['tables'])} table cell(s) with a broken "
                                       "text layer re-read by Tesseract")

    garbled = signals["garbled_share"] > GARBLED_PAGE
    if not (page_type in ("scanned", "mixed") or garbled):
        return result, None
    if garbled:
        result["reason"] += f"; but {signals['garbled_share']:.0%} of Indian-script words are garbled -> OCR"
        if ocr_lang == "auto":
            text = page.get_text()
            ocr_lang = "tam" if sum(script_of(c) == "Tamil" for c in text) > \
                sum(script_of(c) == "Devanagari" for c in text) else "hin"
    return result, {"image": page_image(page), "lang": ocr_lang}


def picture_ink(result, ocr):
    """How dark the page's pictures are: the ink share of the cleaned page, taken over the part pictures cover (a
    photo on half a page is as dark as a full-page one)."""
    cover = result["signals"].get("image_cover", 1)
    return min(1.0, ocr["quality"].get("ink", 0) / cover) if cover >= 0.2 else ocr["quality"].get("ink", 0)


def finish_page(result, ocr=None, learner=None):
    """Last part of a page, after OCR: what the router learns, word fixes, blank sheets and photos, flags,
    final text and languages."""
    page_type = result["type"]
    if ocr is not None:
        result["ocr"] = ocr
        result["route"].append("OpenCV clean-up → " + " → ".join(ocr["steps"]))
        if learner:
            if ocr.get("_router_outcome"):
                learner.record_ocr(*ocr["_router_outcome"])
            fixed = 0
            for ln in ocr["lines"]:
                ln["text"], n = learner.fix_text(ln["text"])
                fixed += n
            if fixed:
                ocr["text"] = lines_text(ocr["lines"])
                result["route"].append(f"{fixed} learned word fix(es) applied")
        if ocr.get("tables") and not result["tables"]:  # a ruled table in the picture (not already read from the PDF)
            result["tables"] = ocr["tables"]
        if ocr.get("blank"):  # a scanned empty sheet
            page_type = result["type"] = "blank"
            result["reason"] = (f"a scanned page with almost no ink ({ocr['quality']['ink']:.2%}) and no "
                                "writing PaddleOCR could find: an empty sheet")
        # A picture with hardly any words that is mostly dark is a photo/graphic; a short typed note is mostly paper
        elif page_type == "scanned" and ocr["words"] < 15 and picture_ink(result, ocr) >= PHOTO_INK:
            page_type = result["type"] = "image"
            result["reason"] = (f"a picture with only {ocr['words']} words, {picture_ink(result, ocr):.0%} of it dark "
                                "-> a photo/graphic, not a scanned document")
        if ocr["confidence"] < REVIEW_BELOW and page_type != "blank":
            result["flags"].append(f"low OCR confidence ({ocr['confidence']:.0f}%) - check by hand")
        if ocr.get("ai_read"):
            result["flags"].append("the OCR readers were unsure, so the local AI read this page; it gives no "
                                   "confidence score - check important values by hand")

    if page_type == "blank":
        result["flags"].append("blank page - skipped")
    result["segments"] = final_segments(result)
    result["final_text"] = "\n".join(s["text"] for s in result["segments"])
    result["languages"] = page_languages(result["segments"])
    return result


# ------------------------------------------------------------------ a page that fails must not stop the document

def _why(error):
    return f"{type(error).__name__}: {error}"[:200]


def failed_page(number, error):
    """A page that could not even be measured (e.g. damaged inside the PDF). It stays in the results, flagged, and the
    rest of the document is still read. "error" holds the reason; results with it are never cached."""
    return {"page": number, "type": "error", "reason": f"the page could not be read ({_why(error)})",
            "signals": {"chars": 0, "image_cover": 0.0, "tables": 0, "garbled_share": 0.0}, "route": [],
            "blocks": [], "tables": [], "ocr": None, "flags": ["this page could not be read - check it by hand"],
            "segments": [], "final_text": "", "languages": [], "error": _why(error)}


def ocr_failed(result, error):
    """OCR broke on this page: keep what was read straight from the PDF, and flag the page."""
    result["error"] = _why(error)
    result["flags"].append(f"the OCR could not read this page ({type(error).__name__}) - check it by hand")


def finish_safely(result, ocr, learner):
    try:
        return finish_page(result, ocr, learner)
    except Exception as e:  # noqa: BLE001
        result.update(segments=[], final_text="", languages=[], error=_why(e))
        result["flags"].append(f"this page could not be finished ({type(e).__name__}) - check it by hand")
        return result


def process_page(page, number, mode="Auto", ocr_lang="auto", ai_reread=False, learner=None):
    """Run the whole chain on one page. learner (learning.Learner) adds everything learned so far."""
    t0 = time.time()
    try:
        result, job = start_page(page, number, ocr_lang, learner)
    except Exception as e:  # noqa: BLE001
        result, job = failed_page(number, e), None
        result["seconds"] = round(time.time() - t0, 2)
        return result
    ocr = None
    if job:
        try:
            ocr = ocr_page(job["image"], mode, job["lang"], ai_reread, learner)
        except Exception as e:  # noqa: BLE001
            ocr_failed(result, e)
    result = finish_safely(result, ocr, learner)
    result["seconds"] = round(time.time() - t0, 2)
    return result


def process_pages(pages, mode="Auto", ocr_lang="auto", ai_reread=False, learner=None, workers=1, progress=None):
    """The whole chain on many pages; results come back in page order. With workers > 1, up to that many pages
    are read (OCR) at the same time, each in its own thread. This thread does everything that uses the PDF
    library or learns, and keeps at most 2 x workers page pictures waiting, so memory stays flat however long
    the document is. progress(done, total) is called from this thread after every page."""
    n = len(pages)
    if workers <= 1:
        results = []
        for i, page in enumerate(pages):
            results.append(process_page(page, i + 1, mode, ocr_lang, ai_reread, learner))
            if progress:
                progress(i + 1, n)
        return drop_running_lines(results)

    results, pending = [None] * n, {}

    def read(job):  # in a worker thread: only the OCR ladder, which never touches the PDF
        t, w = time.time(), waited()
        try:
            ocr, error = ocr_page(job["image"], mode, job["lang"], ai_reread, learner), None
        except Exception as e:  # noqa: BLE001  handed back to this thread, which flags the page
            ocr, error = None, e
        return ocr, error, time.time() - t - (waited() - w)  # waiting for a shared reader is not time on this page

    def finish(i, result, ocr, seconds):
        t = time.time()
        results[i] = result if result.get("type") == "error" else finish_safely(result, ocr, learner)
        results[i]["seconds"] = round(seconds + time.time() - t, 2)
        if progress:
            progress(n - results.count(None), n)

    with ThreadPoolExecutor(workers) as pool:
        for i, page in enumerate(pages):
            t = time.time()
            try:
                result, job = start_page(page, i + 1, ocr_lang, learner)
            except Exception as e:  # noqa: BLE001
                result, job = failed_page(i + 1, e), None
            if job is None:
                finish(i, result, None, time.time() - t)
            else:
                pending[pool.submit(read, job)] = (i, result, time.time() - t)
            while len(pending) >= 2 * workers or (pending and i == n - 1):
                for f in wait(pending, return_when=FIRST_COMPLETED)[0]:
                    j, started, spent = pending.pop(f)
                    ocr, error, seconds = f.result()
                    if error is not None:
                        ocr_failed(started, error)
                    finish(j, started, ocr, spent + seconds)
    return drop_running_lines(results)


RUNNING_SHARE = 0.6  # a line at the top or bottom of at least this share of the pages (and of 3) repeats
RUNNING_EDGE = 0.15  # ... and sits in the top or bottom 15% of the page (A4 margins are about 9%): a paragraph that
                     # happens to end several pages (in the middle of the page) is not a footer


def drop_running_lines(results):
    """A line repeated at the top or the bottom of most pages (a running header or footer; page numbers and other
    digits ignored, so "Page 1 of 4" and "Page 2 of 4" match) is not part of each page's own text. It is left out of
    the page's final text, languages and translation, and kept in result["running"] (with "top" or "bottom")."""
    pages = [r for r in results if r and r.get("segments")]
    if len(pages) < 3:
        return results

    def key(text):
        return re.sub(r"\d+", "#", " ".join(text.lower().split()))

    def near_edge(r, seg, where):
        """Whether a line sits in the top or bottom band of its page (pages read before 10 Dec 2026, and lines
        without a position, were not measured: judged by their text alone, as before)."""
        if seg.get("bbox") and r.get("page_size"):
            y0, y1, h = seg["bbox"][1], seg["bbox"][3], r["page_size"][1]
        elif seg.get("box") and (r.get("ocr") or {}).get("size"):
            y0, y1, h = seg["box"][1], seg["box"][3], r["ocr"]["size"][1]
        else:
            return True
        return y1 <= RUNNING_EDGE * h if where == "top" else y0 >= (1 - RUNNING_EDGE) * h

    def ends(r):  # the first 2 and last 2 lines of a page, if they sit near the top or bottom edge
        segs = r["segments"]
        return [(i, w) for i, w in ((i, "top" if i < 2 else "bottom")
                                    for i in sorted({0, 1, len(segs) - 2, len(segs) - 1}) if 0 <= i < len(segs))
                if near_edge(r, segs[i], w)]

    seen = {}
    for r in pages:
        for k in {key(r["segments"][i]["text"]) for i, _ in ends(r)}:
            seen[k] = seen.get(k, 0) + 1
    running = {k for k, n in seen.items() if n >= max(3, RUNNING_SHARE * len(pages)) and re.search(r"[^\W\d_]", k)}
    for r in pages if running else []:
        segs = r["segments"]
        out = {i: where for i, where in ends(r) if key(segs[i]["text"]) in running}
        if out and len(out) < len(segs):  # never empties a page
            r["running"] = [{"text": segs[i]["text"], "where": where, "bbox": segs[i].get("bbox")}
                            for i, where in sorted(out.items())]
            r["segments"] = [s for i, s in enumerate(segs) if i not in out]
            r["final_text"] = "\n".join(s["text"] for s in r["segments"])
            r["languages"] = page_languages(r["segments"])
            r["route"].append(f"{len(out)} repeating header/footer line(s) left out of the page text")
    return results


UNITS = {"bbox": "where text read from the PDF sits: points (1/72 inch) from the page's top left corner",
         "box": "where text read by OCR sits: pixels of the cleaned page picture the OCR read (its width and height: "
                "ocr.size), from its top left corner",
         "size": "letter size in points", "conf": "how sure the reading is, in % (text from the PDF itself: 100)",
         "language": "language code, e.g. en, hi, ta, zh, fr (hi+en: Hindi with over 30% of its letters in English; "
                     "the same for ta+en, zh+en); \"-\": could not tell (no letters, or under 40 letters of words in "
                     "Latin script: a label, a number, a short line)"}


def results_file(results, filename):
    """The results as one file for a person or another program: the file's name, the pipeline's version and what
    the positions and numbers mean, then the pages."""
    return {"file": filename, "pipeline_version": VERSION, "units": UNITS, "pages": to_json_ready(results)}


def to_json_ready(results):
    out = []
    for r in results:
        r = dict(r)
        if r.get("ocr"):
            r["ocr"] = {k: v for k, v in r["ocr"].items() if not k.startswith("_")}
        out.append(r)
    return out
