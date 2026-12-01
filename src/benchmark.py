"""
benchmark.py - how good and how fast is each OCR route, measured against the answer keys in samples/truth/.

For every scanned/photo page that has an answer key it runs:
    Tesseract only  |  PaddleOCR only  |  Auto (the ladder)
and reports text accuracy, words found, handwriting found (sample_18) and time.
Results: printed + saved to output/benchmark.csv. Re-run after any change to see if it got better.

Run it from the project folder:   python src/benchmark.py
"""

import csv
import difflib
import re
import sys
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TRUTH = ROOT / "samples" / "truth"
OUT = ROOT / "output"
MODES = ["Tesseract", "PaddleOCR", "Auto"]


def norm(s):
    s = unicodedata.normalize("NFKC", s).lower()
    return re.sub(r"\s+", " ", s).strip()


def accuracy(found, truth):
    """Character-level similarity 0-100% (1.0 = identical text)."""
    return 100 * difflib.SequenceMatcher(None, norm(found), norm(truth), autojunk=False).ratio()


def word_recall(found, truth):
    """Share of the answer key's words that appear in the OCR output."""
    t = re.findall(r"\w+", norm(truth))
    f = set(re.findall(r"\w+", norm(found)))
    return 100 * sum(w in f for w in t) / max(1, len(t))


def handwriting_found(found):
    values = (TRUTH / "sample_18_p1_handwriting.txt").read_text().split("\n")
    squash = lambda s: re.sub(r"\W", "", norm(s))  # noqa: E731  ignore spaces/punctuation
    return 100 * sum(squash(v) in squash(found) for v in values if v.strip()) / len([v for v in values if v.strip()])


def main():
    rows = []
    pages = sorted(p for p in TRUTH.glob("sample_*_p*.txt") if "handwriting" not in p.name)
    print(f"{'page':<16}{'mode':<11}{'accuracy':>9}{'words':>7}{'conf':>6}{'time':>7}  route")
    for tp in pages:
        stem, pg = tp.stem.rsplit("_p", 1)
        src = next((ROOT / "samples").glob(stem + ".*"))
        doc = P.open_document(src.read_bytes(), src.name)
        truth = tp.read_text(encoding="utf-8")
        lang = "hin" if stem == "sample_14" else "auto"
        for mode in MODES:
            t = time.time()
            r = P.ocr_page(doc[int(pg) - 1], mode, lang)
            secs = time.time() - t
            row = {"page": f"{stem} p{pg}", "mode": mode, "accuracy": round(accuracy(r["text"], truth), 1),
                   "word_recall": round(word_recall(r["text"], truth), 1), "confidence": r["confidence"],
                   "seconds": round(secs, 1), "route": " → ".join(r["steps"])}
            if stem == "sample_18":
                row["handwriting_found"] = round(handwriting_found(r["text"]), 1)
            rows.append(row)
            hw = f"  handwriting {row['handwriting_found']:.0f}%" if "handwriting_found" in row else ""
            print(f"{row['page']:<16}{mode:<11}{row['accuracy']:>8.1f}%{row['word_recall']:>6.0f}%"
                  f"{row['confidence']:>5.0f}%{secs:>6.1f}s  {row['route']}{hw}")
        print()
    print("AVERAGE")
    for mode in MODES:
        rs = [r for r in rows if r["mode"] == mode]
        print(f"  {mode:<10} accuracy {sum(r['accuracy'] for r in rs) / len(rs):5.1f}%   words found "
              f"{sum(r['word_recall'] for r in rs) / len(rs):5.1f}%   time per page {sum(r['seconds'] for r in rs) / len(rs):5.1f}s")
    OUT.mkdir(exist_ok=True)
    with open(OUT / "benchmark.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + ["handwriting_found"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {OUT / 'benchmark.csv'}")


if __name__ == "__main__":
    main()
