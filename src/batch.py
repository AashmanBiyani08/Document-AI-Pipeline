"""
batch.py - run the pipeline on a whole folder of documents at once (Phase 1 "batch processing").

    python src/batch.py                      # all samples
    python src/batch.py "path/to/folder"     # your own folder
    python src/batch.py FOLDER --mode Tesseract
    python src/batch.py FOLDER --translate en  # also translate every page (local AI, see translate.py)
    python src/batch.py FOLDER --mask          # also save a copy of each file with personal data hidden

For every file it saves output/batch/<file>.json (everything extracted) and one overview,
output/batch/summary.csv, listing page types, languages, pages that need a human check, and time.
With --translate it also saves output/batch/<file>.<language>.txt, adds the translation to the JSON, and saves the
translated document in its original layout as output/batch/<file>.<language>.pdf (step 7, rebuild.py).
With --mask it also saves a copy with personal data hidden: output/batch/<file>.masked.pdf (mask.py).
It uses everything learned so far, and files processed before come back from the cache instantly.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402
import summary as S  # noqa: E402
import mask as M  # noqa: E402
import rebuild as RB  # noqa: E402
import translate as T  # noqa: E402
from learning import Learner  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "batch"
TYPES = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def options():
    ap = argparse.ArgumentParser(description="Run the pipeline on every PDF and picture in a folder.")
    ap.add_argument("folder", nargs="?", default=str(ROOT / "samples"), help="the folder (default: the samples)")
    ap.add_argument("--mask", action="store_true", help="also save a copy with personal data hidden")
    ap.add_argument("--mode", default="Auto", choices=["Auto", "Tesseract", "PaddleOCR"], help="OCR for scanned pages")
    ap.add_argument("--translate", metavar="LANG", choices=T.TARGETS,
                    help="also translate every page into this language: " + ", ".join(T.TARGETS))
    return ap.parse_args()


def main():
    opts = options()
    mode, target, folder = opts.mode, opts.translate, Path(opts.folder)
    if not folder.is_dir():
        print(f"No such folder: {folder}")
        return
    files = [f for f in sorted(folder.iterdir()) if f.suffix.lower() in TYPES]
    if not files:
        print(f"No PDFs or pictures ({', '.join(sorted(TYPES))}) in {folder}")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    learner = Learner()
    translator = None
    if target:
        ready, msg = T.L.status()
        if not ready:
            print(f"Translation skipped: {msg}\n")
            target = None
        else:
            translator = T.Translator()
    settings = {"mode": mode, "lang": "auto", "ai_reread": False}
    rows, t_all = [], time.time()
    print(f"Processing {len(files)} file(s) from {folder} (OCR mode: {mode})\n")
    skipped = []
    for f in files:
        data = f.read_bytes()
        t0 = time.time()
        key = learner.cache_key(data, settings)
        results = learner.cache_get(key)
        cached = results is not None
        if not cached:
            try:
                doc = P.open_document(data, f.name)
            except P.DocumentError as e:  # one unreadable file must not stop the batch
                skipped.append(f.name)
                print(f"  {f.name:<16} skipped: {e}")
                continue
            results = P.process_pages(list(doc), mode, "auto", learner=learner, workers=P.READ_WORKERS)
            learner.cache_put(key, results)
            learner.log(f.name, results, settings)
        if opts.mask and S.personal_data("\n".join(r["final_text"] for r in results)):
            (OUT / f"{f.stem}.masked.pdf").write_bytes(M.mask_pdf(data, f.name, results)[0])
        if translator:
            for r in results:
                r["translation"] = translator.translate_page(r, target)
            (OUT / f"{f.stem}.{target}.txt").write_text(
                "\n\n".join(f"=== Page {r['page']} ===\n{r['translation']['text']}" for r in results), encoding="utf-8")
            pdf, _ = RB.rebuild(data, f.name, results, {r["page"]: r["translation"] for r in results}, translator, target)
            (OUT / f"{f.stem}.{target}.pdf").write_bytes(pdf)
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
    if not rows:
        print("\nNone of the files could be read.")
        return
    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} files, {sum(r['pages'] for r in rows)} pages in {time.time() - t_all:.0f} s. "
          f"{sum(bool(r['needs_review_pages']) for r in rows)} file(s) need a human check."
          + (f" Skipped (can't be read): {', '.join(skipped)}." if skipped else ""))
    print(f"Saved: {OUT / 'summary.csv'} and one JSON per file in {OUT}")


if __name__ == "__main__":
    main()
