"""
compare.py - compare two documents: their main fields side by side, and which lines are only in one of them.

Useful for two versions of the same document (what changed?) and for papers about the same goods
(does the lorry receipt match the invoice: same GSTINs, same e-way bill, same value?).

  fields   every field found in either document (fields.py), with both values and whether they agree.
           Amounts agree when they are the same number (56,150.00 = 56150); other values when they are the same
           apart from spaces, punctuation and capitals.
  parties  GSTINs found in each document (any role) and which appear in both: the same business.
  lines    lines only in the first / only in the second document (spaces and capitals ignored), and how similar the
           two texts are overall (0-100 %, word by word).

    python src/compare.py samples/sample_04.pdf samples/sample_08.pdf
"""

import difflib
import re
import sys
from pathlib import Path

from fields import amount_of, find_gstins, _squash


def _same(a, b):
    """Do two field values agree? Numbers by value, other text letter for letter (spaces/punctuation ignored)."""
    if a is None or b is None:
        return None
    na, nb = amount_of(a.strip()), amount_of(b.strip())
    if na is not None and nb is not None and re.fullmatch(r"[\d.,\s]+", a.strip() + b.strip()):
        return abs(na - nb) < 0.005
    return _squash(a) == _squash(b)


def _norm(line):
    return re.sub(r"\s+", " ", line).strip().lower()


def _lines(results):
    return [ln.strip() for r in results for ln in r["final_text"].splitlines() if ln.strip()]


def compare(sum_a, results_a, sum_b, results_b):
    """Both documents' summaries (summary.summarize) and page results -> the comparison (see the top of the file)."""
    fa, fb = {}, {}
    for f in sum_a.get("fields", []):
        fa.setdefault(f["field"], f["value"])
    for f in sum_b.get("fields", []):
        fb.setdefault(f["field"], f["value"])
    fields = [{"field": k, "a": fa.get(k), "b": fb.get(k), "same": _same(fa.get(k), fb.get(k))}
              for k in list(dict.fromkeys(list(fa) + list(fb)))]

    ga = {g for ln in _lines(results_a) for _, g, _ in find_gstins(ln)}
    gb = {g for ln in _lines(results_b) for _, g, _ in find_gstins(ln)}

    la, lb = _lines(results_a), _lines(results_b)
    na, nb = {_norm(x) for x in la}, {_norm(x) for x in lb}
    # word by word: a digital PDF and a scan of the same page break their lines in different places
    wa, wb = re.findall(r"\w+", _norm(" ".join(la))), re.findall(r"\w+", _norm(" ".join(lb)))
    ratio = difflib.SequenceMatcher(None, wa, wb, autojunk=False).ratio()
    return {"fields": fields,
            "parties": {"both": sorted(ga & gb), "only_a": sorted(ga - gb), "only_b": sorted(gb - ga)},
            "only_a": [x for x in la if _norm(x) not in nb], "only_b": [x for x in lb if _norm(x) not in na],
            "similarity": round(100 * ratio, 1),
            "types": (sum_a.get("doc_type"), sum_b.get("doc_type"))}


def main():
    import pipeline as P
    from summary import summarize
    if len(sys.argv) != 3:
        sys.exit("usage: python src/compare.py FIRST SECOND")
    docs = []
    for path in sys.argv[1:]:
        doc = P.open_document(Path(path).read_bytes(), Path(path).name)
        results = P.process_pages(list(doc), "Auto", "auto", workers=P.READ_WORKERS)
        P.drop_running_lines(results)
        docs += [summarize(results, Path(path).name), results]
    c = compare(*docs)
    print(f"{c['types'][0]} vs {c['types'][1]}: texts {c['similarity']}% alike")
    for f in c["fields"]:
        mark = {True: "same", False: "DIFF", None: "    "}[f["same"]]
        print(f"  {mark}  {f['field']:<28} {f['a'] or '-':<30} {f['b'] or '-'}")
    print(f"  GSTINs in both: {', '.join(c['parties']['both']) or '-'}")
    print(f"  {len(c['only_a'])} line(s) only in the first, {len(c['only_b'])} only in the second")


if __name__ == "__main__":
    main()
