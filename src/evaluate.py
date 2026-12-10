"""
evaluate.py - the final numbers: every target in the project plan (Plan.docx, section 5), measured on the test set,
where the right answer for each page is known. Every number in the report comes from this script.

What is compared with what:
  Page sorting      the type of each page           samples/labels.csv + samples/big/labels.csv (79 pages)
  Languages         the languages of each page      the same two files
  OCR               the text of scanned/photo pages samples/truth/ + samples/big/truth/ (35 answer keys)
  Text extraction   the text of digital text pages  the text make_samples.py put on each page (see below)
  Tables            every cell of every table       the tables make_samples.py drew, on digital and scanned pages
  Personal data     values found and hidden         samples/truth/personal_data.json (planted in sample_19)
  Main fields       invoice no., date, total ...    samples/truth/fields.json
  Time per page     measured during this run        (cost: no paid service is called anywhere in the code)

Where the text and table answers come from: make_samples.py is run again in memory. Its random numbers are seeded,
so it draws the very same pages (checked below: every page's text must match the real sample file); its files go
to a temporary folder that is thrown away, and the HTML each page was drawn from is kept as the answer.
The 50-page bundle is made of copies of sample pages (its labels.csv says which), so it shares their answers.

Nothing in data/ changes: what the system learned is used, but read only, and no cached results are used.
Run it from the project folder:   python src/evaluate.py          (about 3-4 minutes; --quick: the 20 samples only)
Results: printed, and saved to output/evaluation.json and output/evaluation_pages.csv
"""

import contextlib
import csv
import io
import json
import re
import sys
import tempfile
import time
import unicodedata
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B  # noqa: E402  same text accuracy measure as the OCR benchmark
import fields as FL  # noqa: E402
import mask as M  # noqa: E402
import pipeline as P  # noqa: E402
from learning import Learner  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"
OUT = ROOT / "output"
TARGETS = {"text": 98.0, "ocr": 90.0, "languages": 95.0, "tables": 90.0}  # Plan.docx, section 5 (in %)
MADE_FROM = re.compile(r"(sample_\d+\.\w+) page (\d+)")


# ------------------------------------------------------------------ answers from the sample generator

class _Html(HTMLParser):
    """Plain text (a line per paragraph, heading or table row) and tables (rows of cell texts) of an HTML snippet."""
    BLOCKS = {"p", "h1", "h2", "h3", "br", "tr", "li", "div", "table"}

    def __init__(self):
        super().__init__()
        self.parts, self.tables, self._cell = [], [], None

    def handle_starttag(self, tag, attrs):
        if tag in self.BLOCKS:
            self.parts.append("\n")
        if tag == "table":
            self.tables.append([])
        elif tag == "tr" and self.tables:
            self.tables[-1].append([])
        elif tag in ("td", "th"):
            self.parts.append(" ")
            self._cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None and self.tables and self.tables[-1]:
            self.tables[-1][-1].append(" ".join("".join(self._cell).split()))
            self._cell = None
        if tag in self.BLOCKS:
            self.parts.append("\n")

    def handle_data(self, data):
        self.parts.append(data)
        if self._cell is not None:
            self._cell.append(data)


def parse_html(snippets):
    """(text, tables) of the HTML snippets drawn on one page, in the order they were drawn."""
    text, tables = [], []
    for html in snippets:
        h = _Html()
        h.feed(html)
        h.close()
        text.append("\n".join(" ".join(ln.split()) for ln in "".join(h.parts).splitlines() if ln.strip()))
        tables += [t for t in h.tables if len(t) >= 2]
    return "\n".join(text), tables


def generator_answers():
    """{(file, page): (text, tables)} for every sample page drawn from HTML, plus the number of pages checked
    against the real sample files."""
    import make_samples as MS  # seeds its random numbers when it is loaded
    tmp = Path(tempfile.mkdtemp())
    MS.OUT, MS.TRUTH_DIR = tmp, tmp / "truth"
    drawn, pages = {}, {}
    real_box, real_scan, real_save = pymupdf.Page.insert_htmlbox, MS.scanned_page, MS.save

    def box(page, rect, text, *a, **k):  # HTML drawn straight onto a page
        drawn.setdefault(id(page.parent), {}).setdefault(page.number + 1, []).append(text)
        return real_box(page, rect, text, *a, **k)

    def scan(doc, html, *a, **k):  # HTML turned into a scanned page
        drawn.setdefault(id(doc), {}).setdefault(len(doc) + 1, []).append(html)
        return real_scan(doc, html, *a, **k)

    def save(doc, name):  # the document is finished: its pages get their file name
        for number, snippets in drawn.get(id(doc), {}).items():
            pages[(name, number)] = snippets
        drawn.clear()  # also drops the HTML drawn on throw-away pages (pictures of a page for a scan)
        return real_save(doc, name)

    pymupdf.Page.insert_htmlbox, MS.scanned_page, MS.save = box, scan, save
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            MS.main()
    finally:
        pymupdf.Page.insert_htmlbox, MS.scanned_page, MS.save = real_box, real_scan, real_save

    checked = 0  # the pages drawn again must be the real samples, or the answers would be for other pages
    for made in sorted(tmp.glob("sample_*.pdf")):
        real, again = pymupdf.open(SAMPLES / made.name), pymupdf.open(made)
        if len(real) != len(again):
            sys.exit(f"{made.name}: drawn again with {len(again)} pages, the sample has {len(real)} - answers unusable")
        for a, b in zip(real, again):
            if a.get_text() != b.get_text():
                sys.exit(f"{made.name} page {a.number + 1}: drawn again with other text than the sample - "
                         "answers unusable (was make_samples.py changed after the samples were made?)")
            checked += 1
    return {k: parse_html(v) for k, v in pages.items()}, checked


# ------------------------------------------------------------------ scoring

def squash(s):
    return "".join(unicodedata.normalize("NFKC", s or "").lower().split())


def table_cells(truth, found):
    """(right, total): cells of the answer table found with the same text, in the same column of the matching row.
    Rows are matched in order: each answer row takes the later found row that agrees with it in the most cells."""
    rows = [[squash(c) for c in row] for row in found]
    right = total = start = 0
    for want in truth:
        want = [squash(c) for c in want]
        total += sum(1 for c in want if c)
        best, at = 0, None
        for i in range(start, len(rows)):
            k = sum(1 for j, c in enumerate(want) if c and j < len(rows[i]) and rows[i][j] == c)
            if k > best:
                best, at = k, i
        if at is not None:
            right, start = right + best, at + 1
    return right, total


def answer_for(label):
    """(sample file, page) whose answers a labelled page shares: itself, or the sample page a bundle page copies."""
    if label["file"].startswith("sample_"):
        return label["file"], int(label["page"])
    m = MADE_FROM.search(label.get("made_from", ""))
    return (m.group(1), int(m.group(2))) if m else None


def pct(right, total):
    return round(100 * right / total, 2) if total else None


# ------------------------------------------------------------------ the run

def main():
    t_all = time.time()
    print("Drawing the samples again in memory for the text and table answers ...", flush=True)
    answers, checked = generator_answers()
    print(f"  {checked} pages drawn again, all identical to the sample files; {len(answers)} pages have HTML answers")

    learner = Learner()
    learner.readonly = True  # use what was learned, change nothing
    labels = list(csv.DictReader(open(SAMPLES / "labels.csv", encoding="utf-8")))
    if "--quick" not in sys.argv:   # --quick: the 20 samples only (a quick check of this script)
        labels += list(csv.DictReader(open(SAMPLES / "big" / "labels.csv", encoding="utf-8")))
    by_file = defaultdict(list)
    for lab in labels:
        by_file[lab["file"]].append(lab)

    results, rows, wall = {}, [], {}
    for name, labs in by_file.items():
        path = SAMPLES / name if (SAMPLES / name).exists() else SAMPLES / "big" / name
        doc = P.open_document(path.read_bytes(), name)
        t = time.time()
        res = P.process_pages(list(doc), learner=learner, workers=P.READ_WORKERS)
        P.drop_running_lines(res)
        wall[name] = (time.time() - t, len(res))
        results[name] = res
        print(f"  read {name}: {len(res)} page(s) in {wall[name][0]:.1f} s", flush=True)
        for lab in labs:
            r = res[int(lab["page"]) - 1]
            want_langs = set() if lab["language"] in ("", "-", "none") else set(lab["language"].split("+"))
            row = {"file": name, "page": int(lab["page"]), "label": lab["page_type"], "sorted_as": r["type"],
                   "sorted_right": r["type"] == lab["page_type"], "languages": "+".join(r["languages"]),
                   "languages_label": lab["language"], "languages_right": set(r["languages"]) == want_langs,
                   "seconds": r.get("seconds"), "ocr": bool(r.get("ocr")), "text_acc": None, "ocr_acc": None,
                   "table_right": None, "table_cells": None}
            stem = Path(name).stem
            for tp in (SAMPLES / "truth" / f"{stem}_p{lab['page']}.txt",
                       SAMPLES / "big" / "truth" / f"{stem}_p{lab['page']}.txt"):
                if tp.exists():
                    row["ocr_acc"] = round(B.accuracy(r["final_text"], tp.read_text(encoding="utf-8")), 2)
            src = answer_for(lab)
            text, tables = answers.get(src, ("", [])) if src else ("", [])
            if lab["page_type"] == "text" and text:
                row["text_acc"] = round(B.accuracy(r["final_text"], text), 2)
            if tables:
                right = total = 0
                for t_ in tables:
                    scores = [table_cells(t_, f["rows"]) for f in r["tables"]] or [(0, sum(map(len, t_)))]
                    best = max(scores, key=lambda x: x[0])
                    right, total = right + best[0], total + best[1]
                row["table_right"], row["table_cells"] = right, total
            rows.append(row)

    # ---- the numbers
    n = len(rows)
    report = {"pipeline_version": P.VERSION, "pages": n, "documents": len(by_file),
              "sorting": {"right": sum(r["sorted_right"] for r in rows), "pages": n,
                          "wrong": [f"{r['file']} p{r['page']}: {r['sorted_as']} (label {r['label']})"
                                    for r in rows if not r["sorted_right"]]},
              "languages": {"right": sum(r["languages_right"] for r in rows), "pages": n,
                            "wrong": [f"{r['file']} p{r['page']}: {r['languages'] or 'none'} "
                                      f"(label {r['languages_label']})" for r in rows if not r["languages_right"]]}}
    report["sorting"]["percent"] = pct(report["sorting"]["right"], n)
    report["languages"]["percent"] = pct(report["languages"]["right"], n)
    for key, kind in (("ocr", "ocr_acc"), ("text", "text_acc")):
        xs = [r for r in rows if r[kind] is not None]
        report[key] = {"pages": len(xs), "average": round(sum(r[kind] for r in xs) / len(xs), 2) if xs else None,
                       "lowest": sorted(((r[kind], f"{r['file']} p{r['page']}") for r in xs))[:5]}
    tab = [r for r in rows if r["table_cells"]]
    scans = ("scanned", "image")   # by the page's label: a digital page with garbled letters is OCR'd, not scanned
    for key, part in (("tables", tab), ("tables_digital", [r for r in tab if r["label"] not in scans]),
                      ("tables_scanned", [r for r in tab if r["label"] in scans])):
        right, total = sum(r["table_right"] for r in part), sum(r["table_cells"] for r in part)
        report[key] = {"pages": len(part), "cells_right": right, "cells": total, "percent": pct(right, total),
                       "by_page": [f"{r['file']} p{r['page']}: {r['table_right']}/{r['table_cells']}" for r in part]}

    # personal data: every planted value found, and hidden by the mask; anything found on the other samples
    key = json.loads((SAMPLES / "truth" / "personal_data.json").read_text(encoding="utf-8"))
    pii = {"planted": 0, "found": 0, "hidden": 0, "missed": [], "on_other_pages": []}
    for lab in labels:
        src = answer_for(lab)
        res_page = results[lab["file"]][int(lab["page"]) - 1]
        text = res_page["final_text"]
        if src and src[0] in key and not src[0].startswith("_"):
            page_text = pymupdf.open(SAMPLES / src[0])[src[1] - 1].get_text()
            masked, found = M.mask_text(text)[0], M.find(text)
            for kind, value in key[src[0]].items():
                if squash(value) not in squash(page_text):
                    sys.exit(f"personal_data.json: {value!r} is not on {src[0]} page {src[1]} - fix the answer key")
                pii["planted"] += 1
                got = [f for f in found if squash(f["value"]) == squash(value)]
                pii["found"] += bool(got)
                pii["hidden"] += squash(value) not in squash(masked)
                if not got:
                    pii["missed"].append(f"{lab['file']} p{lab['page']}: {kind} {M.hidden(value)}")
        else:
            pii["on_other_pages"] += [f"{lab['file']} p{lab['page']}: {f['kind']} {M.hidden(f['value'])}"
                                      for f in M.find(text)]
    report["personal_data"] = pii

    lines = []
    counts = FL.score(SAMPLES, SAMPLES / "truth" / "fields.json", results_for=lambda nm: results[nm],
                      show=lines.append)
    report["fields"] = {k: counts[k] for k in ("right", "close", "wrong", "missing")} | {
        "misses": [ln.strip() for ln in lines if ln.strip() and not ln.strip()[0].isdigit()]}

    # time: per page as each page was read (4 at a time), and the whole run per page
    by_type = defaultdict(list)
    for r in rows:
        if r["seconds"] is not None:
            by_type["scanned/photo (OCR)" if r["ocr"] else "digital (text, tables)"].append(r["seconds"])
    report["time"] = {k: {"pages": len(v), "average_s": round(sum(v) / len(v), 2), "slowest_s": max(v)}
                      for k, v in by_type.items()}
    total_s, total_p = sum(w for w, _ in wall.values()), sum(p for _, p in wall.values())
    report["time"]["all pages"] = {"pages": total_p, "seconds": round(total_s, 1),
                                   "per_page_s": round(total_s / total_p, 2), "threads": P.READ_WORKERS}
    report["cost"] = "no paid service: every tool and model runs on this computer (see the report)"
    report["run_seconds"] = round(time.time() - t_all, 1)

    # ---- print and save
    def line(name, got, target=None):
        mark = "" if target is None or got is None else ("  ✓ target met" if got >= target else f"  ✗ target {target}%")
        print(f"  {name:<34}{got if got is not None else '-'}{'%' if got is not None else ''}{mark}")
    print(f"\nRESULTS (pipeline {P.VERSION}, {n} pages in {len(by_file)} files)")
    line(f"Page sorting ({report['sorting']['right']}/{n})", report["sorting"]["percent"])
    line(f"Languages ({report['languages']['right']}/{n} pages)", report["languages"]["percent"], TARGETS["languages"])
    line(f"OCR ({report['ocr']['pages']} answer keys)", report["ocr"]["average"], TARGETS["ocr"])
    line(f"Text extraction ({report['text']['pages']} pages)", report["text"]["average"], TARGETS["text"])
    for k, nm in (("tables", "Tables, all"), ("tables_digital", "  digital"), ("tables_scanned", "  scanned")):
        line(f"{nm} ({report[k]['cells_right']}/{report[k]['cells']} cells)", report[k]["percent"],
             TARGETS["tables"] if k == "tables" else None)
    print(f"  Personal data: {pii['found']}/{pii['planted']} planted values found, {pii['hidden']} hidden; "
          f"{len(pii['on_other_pages'])} found on other pages")
    f_ = report["fields"]
    print(f"  Main fields: {f_['right']} right, {f_['close']} close, {f_['wrong']} wrong, {f_['missing']} missing")
    for k, v in report["time"].items():
        print(f"  Time, {k}: {v}")
    for k in ("sorting", "languages"):
        for w in report[k]["wrong"]:
            print(f"    {k} wrong: {w}")
    for k in ("ocr", "text"):
        print(f"    {k} lowest: {report[k]['lowest']}")
    for k in ("tables_digital", "tables_scanned"):
        print(f"    {k}: {report[k]['by_page']}")
    for w in pii["missed"] + [f"elsewhere: {x}" for x in pii["on_other_pages"]]:
        print(f"    personal data {w}")
    OUT.mkdir(exist_ok=True)
    (OUT / "evaluation.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(OUT / "evaluation_pages.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {OUT / 'evaluation.json'} and {OUT / 'evaluation_pages.csv'} ({report['run_seconds']} s)")


if __name__ == "__main__":
    main()
