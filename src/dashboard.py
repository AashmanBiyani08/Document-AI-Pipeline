"""
dashboard.py - numbers about everything the pipeline has processed, from its log (data/history.jsonl).

Each run of a document logs one row per page (time, file, page type, route, OCR confidence, seconds). A document
that was run more than once counts once, with its latest run.

    totals      documents, pages, pages read with OCR, pages that need a person (confidence below REVIEW_BELOW %),
                average seconds per OCR page
    by_type     pages per page type
    by_day      pages processed per day
    by_band     OCR pages per confidence band (the same bands as the heatmap)
    documents   one row per document: when, pages, page types, lowest confidence, pages to check

    python src/dashboard.py        prints the totals
"""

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


def _ocr(h):
    return any("OpenCV" in s for s in h.get("route", []))


def overview(history):
    rows = latest_runs(history)
    ocr = [h for h in rows if _ocr(h)]
    check = [h for h in rows if _ocr(h) and h["confidence"] < P.REVIEW_BELOW]
    times = [h["seconds"] for h in ocr if isinstance(h.get("seconds"), (int, float))]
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
                   "avg_seconds_ocr_page": round(sum(times) / len(times), 1) if times else None},
        "by_type": dict(Counter(h["type"] for h in rows).most_common()),
        "by_day": dict(sorted(Counter(h["time"][:10] for h in rows).items())),
        "by_band": {LABELS[b]: bands.get(b, 0) for b in ("sure", "fair", "unsure")},
        "documents": sorted(docs.values(), key=lambda d: d["When"], reverse=True),
    }


def main():
    from learning import DATA, read_jsonl
    o = overview(read_jsonl(DATA / "history.jsonl"))
    t = o["totals"]
    print(f"{t['documents']} documents, {t['pages']} pages ({t['ocr_pages']} read with OCR, {t['to_check']} to check "
          f"below {P.REVIEW_BELOW}%), {t['avg_seconds_ocr_page']} s per OCR page")
    print("pages by type:", o["by_type"])
    print(f"OCR pages by confidence (sure = {SURE}%+):", o["by_band"])


if __name__ == "__main__":
    main()
