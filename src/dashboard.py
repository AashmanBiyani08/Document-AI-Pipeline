"""
dashboard.py - numbers about everything the pipeline has processed, from its log (data/history.jsonl).

Each run of a document logs one row per page (time, file, page type, route, OCR confidence, seconds). A document
that was run more than once counts once, with its latest run.

    totals      documents, pages, pages read with OCR, pages that need a person (confidence below REVIEW_BELOW %),
                average seconds per OCR page and per digital page, words read (pages logged since 10 Dec 2026)
    by_type     pages per page type
    by_tool     pages per tool that read them (PDF text layer, Tesseract, PaddleOCR, TrOCR, the local AI)
    by_day      pages processed per day
    by_band     OCR pages per confidence band (the same bands as the heatmap)
    documents   one row per document: when, pages, page types, lowest confidence, pages to check

Cost: every tool and model runs on this computer, so no page costs a fee (COST_PER_PAGE). Typing time saved is
words read / a typing speed the person enters themself (typing_minutes): the project sets no speed of its own.

    python src/dashboard.py [WORDS_PER_MINUTE]      prints the totals
"""

import re
from collections import Counter

import pipeline as P
from heatmap import SURE, band, LABELS


def latest_runs(history):
    """Only each file's latest run (all pages of one run share its time stamp)."""
    last = {}
    for h in history:
        if h["time"] > last.get(h["file"], ""):
            last[h["file"]] = h["time"]
    return [h for h in history if h["time"] == last[h["file"]]]


COST_PER_PAGE = 0.0  # rupees: no paid service is called anywhere (OCR, the AI models and translation run locally)


def _ocr(h):
    return any("OpenCV" in s for s in h.get("route", []))


def tool_of(h):
    """The tool that read most of a page. Log rows since 10 Dec 2026 say it ("tools"); for older rows it is read off
    the route the OCR ladder wrote: PaddleOCR's reading is kept when it is at least as sure as Tesseract's. When the
    rounded percentages in the route can't tell (a tie, or Tesseract left writing unread), it says so."""
    if h.get("tools"):
        return h["tools"][0]
    route = " → ".join(h.get("route", []))
    if "OpenCV" not in route:
        return "PDF text"
    if "re-read the page" in route:
        return "Local AI (Qwen3-VL)"
    if "an empty sheet" in route:
        return "PaddleOCR"
    tess, pad = re.search(r"Tesseract (\d+)%", route), re.search(r"PaddleOCR (\d+)%", route)
    t, p = (int(tess.group(1)) if tess else None), (int(pad.group(1)) if pad else None)
    if p is not None and t is not None and (p == t or (p < t and "cover only" in route)):
        return "Tesseract or PaddleOCR (not logged)"
    if p is not None and (t is None or p > t):
        return "PaddleOCR" + (" + TrOCR (handwriting)" if re.search(r"improved [1-9]", route) else "")
    return "Tesseract" if t is not None else "not logged"


def typing_minutes(words, words_per_minute):
    """Minutes a person typing at that speed would need for the words the pipeline read instead."""
    return words / words_per_minute if words_per_minute else None


def overview(history):
    rows = latest_runs(history)
    ocr = [h for h in rows if _ocr(h)]
    check = [h for h in rows if _ocr(h) and h["confidence"] < P.REVIEW_BELOW]
    times = [h["seconds"] for h in ocr if isinstance(h.get("seconds"), (int, float))]
    digital = [h["seconds"] for h in rows if not _ocr(h) and isinstance(h.get("seconds"), (int, float))
               and h["type"] != "blank"]
    counted = [h for h in rows if isinstance(h.get("words"), int)]
    docs = {}
    for h in sorted(rows, key=lambda h: (h["file"], h["page"])):
        d = docs.setdefault(h["file"], {"File": h["file"], "When": h["time"], "Pages": 0, "Page types": Counter(),
                                        "Lowest OCR confidence (%)": None, "Pages to check": 0})
        d["Pages"] += 1
        d["Page types"][h["type"]] += 1
        if _ocr(h):
            low = d["Lowest OCR confidence (%)"]
            d["Lowest OCR confidence (%)"] = round(min(h["confidence"], low if low is not None else 100.0))
            d["Pages to check"] += h["confidence"] < P.REVIEW_BELOW
    for d in docs.values():
        d["Page types"] = ", ".join(f"{t} {n}" for t, n in d["Page types"].most_common())
    bands = Counter(band(h["confidence"]) for h in ocr)
    return {
        "totals": {"documents": len(docs), "pages": len(rows), "ocr_pages": len(ocr), "to_check": len(check),
                   "avg_seconds_ocr_page": round(sum(times) / len(times), 1) if times else None,
                   "avg_seconds_digital_page": round(sum(digital) / len(digital), 2) if digital else None,
                   "words": sum(h["words"] for h in counted), "pages_with_words": len(counted),
                   "cost_per_page": COST_PER_PAGE},
        "by_type": dict(Counter(h["type"] for h in rows).most_common()),
        "by_tool": dict(Counter(tool_of(h) for h in rows if h["type"] != "blank").most_common()),
        "by_day": dict(sorted(Counter(h["time"][:10] for h in rows).items())),
        "by_band": {LABELS[b]: bands.get(b, 0) for b in ("sure", "fair", "unsure")},
        "documents": sorted(docs.values(), key=lambda d: d["When"], reverse=True),
    }


def main():
    import sys
    from learning import DATA, read_jsonl
    o = overview(read_jsonl(DATA / "history.jsonl"))
    t = o["totals"]
    def secs(x):  # None: no page of that kind logged yet
        return f"{x} s" if x is not None else "- (none yet)"
    print(f"{t['documents']} documents, {t['pages']} pages ({t['ocr_pages']} read with OCR, {t['to_check']} to check "
          f"below {P.REVIEW_BELOW}%), {secs(t['avg_seconds_ocr_page'])} per OCR page, "
          f"{secs(t['avg_seconds_digital_page'])} per digital page, cost per page Rs {t['cost_per_page']:.2f}")
    print("pages by type:", o["by_type"])
    print("pages by the tool that read them:", o["by_tool"])
    print(f"words read: {t['words']} on {t['pages_with_words']} pages (word counts are logged since 10 Dec 2026)")
    if len(sys.argv) > 1:
        wpm = float(sys.argv[1])
        print(f"typing time saved at {wpm:g} words a minute: {typing_minutes(t['words'], wpm):.0f} minutes")
    print(f"OCR pages by confidence (sure = {SURE}%+):", o["by_band"])


if __name__ == "__main__":
    main()
