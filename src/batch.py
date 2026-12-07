"""
batch.py - run the pipeline on a whole folder of documents at once (Phase 1 "batch processing").

    python src/batch.py                      # all samples
    python src/batch.py "path/to/folder"     # your own folder
    python src/batch.py FOLDER --mode Tesseract
    python src/batch.py FOLDER --translate en  # also translate every page (local AI, see translate.py)

For every file it saves output/batch/<file>.json (everything extracted) and one overview,
output/batch/summary.csv, listing page types, languages, pages that need a human check, and time.
With --translate it also saves output/batch/<file>.<language>.txt and adds the translation to the JSON.
It uses everything learned so far, and files processed before come back from the cache instantly.
"""

import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402
import summary as S  # noqa: E402
from learning import Learner  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "batch"
TYPES = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    mode = sys.argv[sys.argv.index("--mode") + 1] if "--mode" in sys.argv else "Auto"
    target = sys.argv[sys.argv.index("--translate") + 1] if "--translate" in sys.argv else None
    args = [a for a in args if a not in (mode, target)]
    folder = Path(args[0]) if args else ROOT / "samples"
    files = [f for f in sorted(folder.iterdir()) if f.suffix.lower() in TYPES]
    OUT.mkdir(parents=True, exist_ok=True)
    learner = Learner()
    translator = None
    if target:
        import local_ai
        import translate as T
        ready, msg = local_ai.status()
        if not ready:
            print(f"Translation skipped: {msg}\n")
            target = None
        else:
            translator = T.Translator()
    settings = {"mode": mode, "lang": "auto", "ai_reread": False}
    rows, t_all = [], time.time()
    print(f"Processing {len(files)} file(s) from {folder} (OCR mode: {mode})\n")
    for f in files:
        data = f.read_bytes()
        t0 = time.time()
        key = learner.cache_key(data, settings)
        results = learner.cache_get(key)
        cached = results is not None
        if not cached:
            doc = P.open_document(data, f.name)
            results = [P.process_page(page, i, mode, "auto", learner=learner) for i, page in enumerate(doc, 1)]
            learner.cache_put(key, results)
            learner.log(f.name, results, settings)
        if translator:
            for r in results:
                r["translation"] = translator.translate_page(r, target)
            (OUT / f"{f.stem}.{target}.txt").write_text(
                "\n\n".join(f"=== Page {r['page']} ===\n{r['translation']['text']}" for r in results), encoding="utf-8")
        (OUT / f"{f.stem}.json").write_text(json.dumps(P.to_json_ready(results), ensure_ascii=False, indent=1),
                                            encoding="utf-8")
        flagged = [r["page"] for r in results if r["flags"] and r["type"] != "blank"]
        row = {"file": f.name, "pages": len(results), "doc_type": S.guess_type("\n".join(r["final_text"] for r in results))[0],
               "page_types": " ".join(r["type"] for r in results),
               "languages": " ".join(sorted({c for r in results for c in r["languages"]})),
               "tables": sum(len(r["tables"]) for r in results), "needs_review_pages": " ".join(map(str, flagged)),
               "translated_to": target or "",
               "translation_checks": sum(len(r["translation"]["flags"]) for r in results) if target else "",
               "seconds": round(time.time() - t0, 1), "from_cache": cached}
        rows.append(row)
        print(f"  {f.name:<16} {row['pages']:>2} p  {row['doc_type']:<20} {row['page_types']:<38} "
              f"{'⚠ review p' + row['needs_review_pages'] if flagged else '':<14} {row['seconds']:>5}s"
              f"{'  (cache)' if cached else ''}")
    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(files)} files, {sum(r['pages'] for r in rows)} pages in {time.time() - t_all:.0f} s. "
          f"{sum(bool(r['needs_review_pages']) for r in rows)} file(s) need a human check.")
    print(f"Saved: {OUT / 'summary.csv'} and one JSON per file in {OUT}")


if __name__ == "__main__":
    main()
