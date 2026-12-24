"""
check_tools.py - checks that every tool is installed AND does its job on our samples.

Each check runs one tool on the sample that was made to test it, then prints:
  PASS / FAIL, how long it took, and a short result (for OCR: how close the text is to the right answer).

Pictures made along the way (cleaned-up scans etc.) are saved in output/check_tools/ so you can look at them.

Run it from the project folder:   python src/check_tools.py
Run just some checks:             python src/check_tools.py tesseract camelot
The first run of PaddleOCR / TrOCR downloads their models (a few minutes, once only).
The two local AI checks need Ollama + its models (see README, section Local AI).
"""

import difflib
import re
import shutil
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"
OUT = ROOT / "output" / "check_tools"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pymupdf  # noqa: E402
from make_samples import HINDI, LOREM  # noqa: E402  (the exact text we put in the samples)

# The right answers for the OCR checks (what is printed on the page)
TRUTH_07 = ("Riverstone Housing Society Notice of Annual General Meeting " + " ".join(LOREM[:4]) +
            " All members are requested to attend on Sunday, 14 December 2026 at 10:30 am in the "
            "community hall. Please bring your membership card. Secretary")
TRUTH_14 = "सूचना " + " ".join(HINDI * 2)


# --------------------------------------------------------------------------- helpers
def page_png(sample, page=1, dpi=300):
    """Turn one PDF page into a PNG file (OCR tools read pictures, not PDFs)."""
    path = OUT / f"{Path(sample).stem}_p{page}.png"
    if not path.exists() or path.stat().st_mtime < (SAMPLES / sample).stat().st_mtime:  # redo if sample changed
        pymupdf.open(SAMPLES / sample)[page - 1].get_pixmap(dpi=dpi).save(path)
    return str(path)


def similarity(found, truth):
    """0-100%: how close the OCR text is to the right answer (spaces/case ignored)."""
    norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()  # noqa: E731
    return 100 * difflib.SequenceMatcher(None, norm(found), norm(truth), autojunk=False).ratio()


RESULTS = []


def check(name, tool):
    """Decorator: runs a check, times it, catches errors so one failure doesn't stop the rest."""
    def wrap(fn):
        def run():
            print(f"\n=== {name} ===")
            t = time.time()
            try:
                ok, summary = fn()
            except Exception as e:  # noqa: BLE001
                ok, summary = False, f"ERROR: {type(e).__name__}: {str(e).splitlines()[0][:150]}"
            secs = time.time() - t
            print(f"{'PASS' if ok else 'FAIL'}  ({secs:.1f}s)  {summary}")
            RESULTS.append((tool, name, ok, secs, summary))
        run.tool = tool
        return run
    return wrap


# --------------------------------------------------------------------------- checks
def clean_scan(gray):
    """Remove specks (median blur) then make the page pure black-and-white (Otsu picks the cut-off)."""
    import cv2
    return cv2.threshold(cv2.medianBlur(gray, 3), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def find_tilt(bw):
    """Turn the page in small steps; the angle where the text rows line up best gives the sharpest
    pattern of dark rows / white gaps. Returns the angle (degrees) that straightens the page."""
    import cv2
    import numpy as np
    ink = 255 - bw
    small = cv2.resize(ink, (800, int(800 * ink.shape[0] / ink.shape[1])))
    h, w = small.shape

    def sharpness(angle):
        turned = cv2.warpAffine(small, cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1), (w, h))
        rows = turned.sum(axis=1).astype(float)
        return ((rows[1:] - rows[:-1]) ** 2).sum()
    rough = max(np.arange(-10, 10.01, 0.5), key=sharpness)                 # first in 0.5 deg steps
    return float(max(np.arange(rough - 0.5, rough + 0.51, 0.05), key=sharpness))  # then fine-tune


@check("OpenCV: straighten + clean the skewed noisy invoice (sample_08)", "opencv")
def check_opencv():
    import cv2
    gray = cv2.imread(page_png("sample_08.pdf"), cv2.IMREAD_GRAYSCALE)
    bw = clean_scan(gray)
    tilt = find_tilt(bw)
    h, w = bw.shape
    straight = cv2.warpAffine(bw, cv2.getRotationMatrix2D((w / 2, h / 2), tilt, 1.0), (w, h),
                              flags=cv2.INTER_NEAREST, borderValue=255)
    cv2.imwrite(str(OUT / "sample_08_cleaned.png"), straight)
    ok = abs(abs(tilt) - 3.5) < 0.5  # we tilted it by 3.5 degrees when making it
    return ok, f"found tilt of {abs(tilt):.2f} deg (true: 3.5), saved output/check_tools/sample_08_cleaned.png"


@check("Tesseract: English clean scan (sample_07)", "tesseract")
def check_tesseract_eng():
    import pytesseract
    text = pytesseract.image_to_string(page_png("sample_07.pdf"), lang="eng")
    score = similarity(text, TRUTH_07)
    return score > 90, f"text match {score:.1f}%  (target 90%+)  first words: {' '.join(text.split()[:6])}"


@check("Tesseract: noisy invoice, raw vs after OpenCV cleanup (sample_08)", "tesseract")
def check_tesseract_cleanup():
    import pytesseract
    words = ["Copperleaf", "Traders", "INVOICE", "Corrugated", "Stretch", "Pallet", "Packing", "Bubble",
             "Subtotal", "Total", "Harvest", "Lane"]
    cleaned_path = OUT / "sample_08_cleaned.png"
    if not cleaned_path.exists():
        return False, "run the opencv check first"
    # --psm 11 = "sparse text: find words anywhere" - suits invoices/forms/tables better than the default.
    # On the raw noisy scan Tesseract can spend ages hunting for text in the grain, so give it 20 s max.
    try:
        raw = pytesseract.image_to_string(page_png("sample_08.pdf"), config="--psm 11", timeout=20)
    except RuntimeError:
        raw = ""  # gave up
    clean = pytesseract.image_to_string(str(cleaned_path), config="--psm 11")
    hit = lambda t: sum(w.lower() in t.lower() for w in words)  # noqa: E731
    return hit(clean) >= hit(raw) and hit(clean) >= 9, \
        f"key words found: raw {hit(raw)}/{len(words)}, after cleanup {hit(clean)}/{len(words)}"


@check("Tesseract: Hindi scan (sample_14)", "tesseract")
def check_tesseract_hin():
    import pytesseract
    text = pytesseract.image_to_string(page_png("sample_14.pdf"), lang="hin")
    score = similarity(text, TRUTH_14)
    return score > 80, f"text match {score:.1f}%  first words: {' '.join(text.split()[:5])}"


@check("Tesseract: detect a clean page turned sideways (sample_07 rotated)", "tesseract")
def check_tesseract_osd_clean():
    import cv2
    import numpy as np
    import pytesseract
    sideways = np.rot90(cv2.imread(page_png("sample_07.pdf"), cv2.IMREAD_GRAYSCALE)).copy()
    osd = pytesseract.image_to_osd(sideways, output_type=pytesseract.Output.DICT)
    return osd["rotate"] in (90, 270), \
        f"says rotate by {osd['rotate']} deg (confidence {osd['orientation_conf']:.1f}; above ~2 is trustworthy)"


@check("Tesseract: detect the poor sideways scan (sample_09 page 2)", "tesseract")
def check_tesseract_osd():
    import cv2
    import pytesseract
    bw = clean_scan(cv2.imread(page_png("sample_09.pdf", page=2), cv2.IMREAD_GRAYSCALE))
    osd = pytesseract.image_to_osd(bw, output_type=pytesseract.Output.DICT)
    return osd["rotate"] in (90, 270), \
        f"says rotate by {osd['rotate']} deg (confidence {osd['orientation_conf']:.1f}; above ~2 is trustworthy)"


@check("PaddleOCR: noisy skewed invoice (sample_08) with the fast 'small' models", "paddleocr")
def check_paddleocr():
    import cv2
    import pipeline as P
    gray = cv2.imread(page_png("sample_08.pdf"), cv2.IMREAD_GRAYSCALE)
    text = " ".join(ln["text"] for ln in P.run_paddle(gray, "eng"))
    truth = (ROOT / "samples" / "truth" / "sample_08_p1.txt").read_text()
    score = similarity(text, truth)
    return score > 85, f"text match {score:.1f}% on the page raw Tesseract can't read (target 85%+)"


@check("TrOCR: handwriting model reads one handwritten line (sample_18)", "trocr")
def check_trocr():
    import cv2
    import pipeline as P
    gray = cv2.imread(page_png("sample_18.pdf"), cv2.IMREAD_GRAYSCALE)
    line = next(ln for ln in P.run_paddle(gray, "eng") if "kavya" in ln["text"].lower())
    text, conf = P.run_trocr(gray, line)
    return "kavya" in text.lower(), f"read {text!r} (confidence {conf:.0f}%), the handwritten name is 'Kavya Imaginary'"


@check("Camelot: bordered invoice table, lattice mode (sample_04)", "camelot")
def check_camelot_lattice():
    import camelot
    tables = camelot.read_pdf(str(SAMPLES / "sample_04.pdf"), flavor="lattice")
    df = tables[0].df
    df.to_csv(OUT / "sample_04_table.csv", index=False)
    ok = df.shape == (10, 5) and "Corrugated" in df.iloc[1, 1]  # header + 6 items + 3 total rows, 5 columns
    return ok, f"{len(tables)} table, {df.shape[0]} rows x {df.shape[1]} cols (expected 10 x 5), " \
               f"row 2 = {list(df.iloc[1])}"


@check("Camelot: borderless price list, stream mode (sample_06)", "camelot")
def check_camelot_stream():
    import camelot
    tables = camelot.read_pdf(str(SAMPLES / "sample_06.pdf"), flavor="stream")
    df = max((t.df for t in tables), key=len)
    df.to_csv(OUT / "sample_06_table.csv", index=False)
    found = sum(any("Basmati" in c or "Poha" in c for c in row) for row in df.values.tolist())
    return found == 2 and df.shape[1] >= 3, f"{df.shape[0]} rows x {df.shape[1]} cols, first and last item found: {found == 2}"


@check("pdfplumber: bordered invoice table, for comparison (sample_04)", "pdfplumber")
def check_pdfplumber_table():
    import pdfplumber
    with pdfplumber.open(SAMPLES / "sample_04.pdf") as pdf:
        rows = pdf.pages[0].extract_table()
    return len(rows) == 10 and len(rows[0]) == 5, f"{len(rows)} rows x {len(rows[0])} cols (expected 10 x 5)"


@check("Ollama + TranslateGemma: Hindi and Tamil into English, numbers unchanged", "ollama")
def check_translate():
    import local_ai
    import translate as T
    from make_samples import TAMIL
    ready, msg = local_ai.status()
    if not ready:
        return False, msg
    tr = T.Translator(use_saved=False)  # always ask the model; never reuse a saved answer
    hindi = "कुल बिक्री ₹1,25,000 रही, जो पिछले साल से 12% अधिक है।"  # total sales ₹1,25,000, up 12% on last year
    en_hi, flag_hi = tr.ai_translate(hindi, "hi", "en")
    en_ta, flag_ta = tr.ai_translate(TAMIL[0], "ta", "en")  # agriculture in Tamil Nadu
    ok = flag_hi is None and flag_ta is None and "sales" in en_hi.lower() and "agricultur" in en_ta.lower()
    return ok, f"Hindi -> {en_hi!r} | Tamil -> {en_ta!r}"


@check("Ollama + Qwen3-VL: reads a clean scan (sample_07), then summarises it", "ollama")
def check_assistant():
    import local_ai
    ready, msg = local_ai.status(local_ai.ASSISTANT_MODEL)
    if not ready:
        return False, msg
    text = local_ai.read_page(open(page_png("sample_07.pdf", dpi=150), "rb").read()) or ""
    score = similarity(text, TRUTH_07)
    summary, error = local_ai.summarize("=== Page 1 ===\n" + text)
    date_ok = re.search(r"14(th)?\s+dec|dec\w*\s+14", (summary or "").lower())  # the meeting date, any spelling
    ok = score > 90 and bool(summary) and bool(date_ok)
    return ok, f"text match {score:.1f}% (target 90%+) | summary: {(summary or error or '')[:90]!r}"


@check("Ollama + IndicOCR (optional): reads one Hindi line (sample_14)", "ollama")
def check_hindi_handwriting():
    import cv2
    import local_ai
    import pipeline as P
    ready, msg = local_ai.status(local_ai.HANDWRITING_MODEL)
    if not ready:
        return True, "not set up, which is fine: it is optional (python src/local_ai.py --setup handwriting)"
    gray = cv2.imread(page_png("sample_14.pdf"), cv2.IMREAD_GRAYSCALE)
    line = max(P.run_paddle(gray, "hin"), key=lambda ln: ln["conf"] * (len(ln["text"]) > 20))
    x0, y0, x1, y1 = (int(v) for v in line["box"])
    text, conf = local_ai.read_line(P.png_bytes(gray[max(0, y0 - 8):y1 + 8, max(0, x0 - 8):x1 + 8]))
    score = similarity(text, line["text"])
    return score > 85, f"read {text!r} ({conf:.0f}% sure), {score:.0f}% the same as PaddleOCR's surest line"


CHECKS = [check_opencv, check_tesseract_eng, check_tesseract_cleanup, check_tesseract_hin,
          check_tesseract_osd_clean, check_tesseract_osd,
          check_paddleocr, check_trocr, check_camelot_lattice, check_camelot_stream,
          check_pdfplumber_table, check_translate, check_assistant,
          check_hindi_handwriting]


def main():
    wanted = {a.lower() for a in sys.argv[1:]}
    if "tesseract" in wanted or not wanted:
        if not shutil.which("tesseract"):
            print("Tesseract program not found. Install it with:  brew install tesseract tesseract-lang")
    for c in CHECKS:
        if not wanted or c.tool in wanted:
            c()
    print("\n" + "=" * 78 + "\nSUMMARY\n" + "=" * 78)
    for tool, name, ok, secs, _ in RESULTS:
        print(f"{'PASS' if ok else 'FAIL'}  {secs:6.1f}s  {name}")
    passed = sum(r[2] for r in RESULTS)
    print(f"\n{passed} of {len(RESULTS)} checks passed.")


if __name__ == "__main__":
    main()
