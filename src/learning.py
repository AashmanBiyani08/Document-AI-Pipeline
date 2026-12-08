"""
learning.py - how the system gets better the more it is used.

Everything it learns is saved as plain files in data/ (open them to see exactly what it learned):

  1. data/feedback.jsonl     every correction a person saves in the demo screen ("Teach the system")
  2. data/word_fixes.json    OCR mistakes people corrected (e.g. "Copperleat" -> "Copperleaf"),
                             applied automatically to all future OCR text
  3. data/sorter.pkl         a small decision tree that sorts pages, trained on the answer key + all corrections.
                             Used instead of the hand-written rules ONLY when it does better in a fair test.
  4. data/ocr_outcomes.jsonl for every page Tesseract tried: how messy the picture was + how well Tesseract did.
                             From this the ROUTER learns which pages Tesseract can't handle and sends them
                             straight to PaddleOCR -> hard pages get faster.
  5. data/history.jsonl      every page processed (type, route, confidence, time) - for the speed numbers
  6. data/cache/             a document processed before (same file, same settings, same knowledge) comes back instantly

From the terminal:
    python src/learning.py                     retrain from everything collected so far and show what it knows
    python src/learning.py --practice          process all samples once to collect experience, then retrain
    python src/learning.py --practice FOLDER   same, on your own folder of documents
"""

import csv
import difflib
import hashlib
import json
import math
import os
import pickle
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
# ONLINE DEMO MODE (the hosted app; Streamlit Community Cloud runs apps from /mount/src/...):
# nothing a visitor uploads is stored, and visitors cannot teach the system (one person can't change results for others)
PUBLIC = os.environ.get("PUBLIC_DEMO") == "1" or str(ROOT).startswith("/mount/src")
SHARED = os.environ.get("SHARED_DEMO") == "1"  # shared from this computer through a link (share.sh): every feature,
                                              # but visitors change nothing and nothing of theirs is kept
DATA = Path(tempfile.gettempdir()) / "document-ai-pipeline-data" if PUBLIC else ROOT / "data"
SAMPLES = ROOT / "samples"
PUNCT = ".,;:!?()[]{}\"'“”‘’|"
PRE_OCR = {"image": "scanned"}  # before OCR a photo and a scan look the same; the photo check happens after OCR
SKIP_IF_BELOW = 0.15            # router skips Tesseract when P(Tesseract is good enough) is below this


def _read_jsonl(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _append_jsonl(path, rows):
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _sorter_vec(signals):
    return [math.log1p(signals["chars"]), signals["image_cover"], signals["tables"], signals["garbled_share"]]


def _router_vec(q):
    return [math.log1p(q["specks_per_mpx"]), q["ink"], math.log1p(q["sharpness"]), q["contrast"]]


class Learner:
    def __init__(self):
        DATA.mkdir(exist_ok=True)
        (DATA / "cache").mkdir(exist_ok=True)
        self.readonly = PUBLIC or SHARED   # online demo / shared link: read what was learned, never write
        self.exploring = False  # practice mode: always try Tesseract, so the router keeps learning
        self.fixes = json.loads((DATA / "word_fixes.json").read_text()) if (DATA / "word_fixes.json").exists() else {}
        self.sorter, self.sorter_info = None, {}
        if (DATA / "sorter.pkl").exists():
            saved = pickle.loads((DATA / "sorter.pkl").read_bytes())
            self.sorter_info = saved["info"]
            self.sorter = saved["tree"] if saved["info"].get("use_learned") else None
        self.router, self.router_info = None, {}
        self.train_router()

    # ------------------------------------------------------------------ 2. word fixes
    def fix_text(self, text):
        n = 0
        for wrong, fix in self.fixes.items():
            text, k = re.subn(rf"(?<!\w){re.escape(wrong)}(?!\w)", fix["to"], text)
            n += k
        return text, n

    def learn_fixes(self, before, after):
        """Compare OCR text with the person's corrected text and remember word-for-word spelling fixes."""
        a, b = before.split(), after.split()
        kept = {w.strip(PUNCT) for w in b}
        new = []
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if op != "replace" or (i2 - i1) != (j2 - j1):
                continue  # only one-word-for-one-word swaps are safe to learn
            for x, y in zip(a[i1:i2], b[j1:j2]):
                x, y = x.strip(PUNCT), y.strip(PUNCT)
                if (len(x) >= 3 and x != y and re.search(r"\w", x) and x not in kept
                        and difflib.SequenceMatcher(None, x.lower(), y.lower()).ratio() >= 0.6):
                    entry = self.fixes.setdefault(x, {"to": y, "times": 0})
                    entry["to"], entry["times"] = y, entry["times"] + 1
                    new.append(f"{x} → {y}")
        (DATA / "word_fixes.json").write_text(json.dumps(self.fixes, ensure_ascii=False, indent=1))
        return new

    def forget_fix(self, wrong):
        if self.readonly:
            return
        self.fixes.pop(wrong, None)
        (DATA / "word_fixes.json").write_text(json.dumps(self.fixes, ensure_ascii=False, indent=1))

    # ------------------------------------------------------------------ 3. page sorter
    def sort(self, signals):
        rule_type, rule_reason = P.sort_page(signals)
        if self.sorter is None:
            return rule_type, rule_reason
        learned = self.sorter.predict([_sorter_vec(signals)])[0]
        if learned == rule_type:
            return rule_type, rule_reason
        i = self.sorter_info
        return learned, (f"learned sorter says {learned} (trained on {i['examples']} labelled pages, fair-test "
                         f"accuracy {i['learned_accuracy']:.0%} vs rules {i['rules_accuracy']:.0%}); "
                         f"the hand-written rules said {rule_type}")

    def _sample_signals(self):
        """Measure every sample page once (cached by file date)."""
        path = DATA / "sample_signals.json"
        cache = json.loads(path.read_text()) if path.exists() else {}
        out = {}
        for f in sorted(SAMPLES.glob("sample_*")):
            key = f"{f.name}|{f.stat().st_mtime}"
            if key not in cache:
                doc = P.open_document(f.read_bytes(), f.name)
                cache[key] = [P.measure(page)[0] for page in doc]
            for i, s in enumerate(cache[key], 1):
                out[(f.name, i)] = s
        path.write_text(json.dumps(cache))
        return out

    def training_set(self):
        signals = self._sample_signals()
        examples = {}
        with open(SAMPLES / "labels.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (r["file"], int(r["page"]))
                if key in signals:
                    examples[key] = (signals[key], PRE_OCR.get(r["page_type"], r["page_type"]))
        for fb in _read_jsonl(DATA / "feedback.jsonl"):  # corrections override the answer key
            if fb.get("correct_type"):
                examples[(fb["file"], fb["page"])] = (fb["signals"], PRE_OCR.get(fb["correct_type"], fb["correct_type"]))
        return list(examples.values())

    def train_sorter(self):
        from sklearn.model_selection import LeaveOneOut, cross_val_predict
        from sklearn.tree import DecisionTreeClassifier
        data = self.training_set()
        X = np.array([_sorter_vec(s) for s, _ in data])
        y = np.array([label for _, label in data])
        rules = np.array([P.sort_page(s)[0] for s, _ in data])
        rules_acc = float((rules == y).mean())
        tree = DecisionTreeClassifier(max_depth=4, random_state=0)
        if len(set(y)) >= 2 and len(y) >= 10:
            # fair test: predict each page with a tree that never saw that page
            learned_acc = float((cross_val_predict(tree, X, y, cv=LeaveOneOut()) == y).mean())
            tree.fit(X, y)
        else:
            learned_acc = 0.0
        use = learned_acc > rules_acc
        self.sorter_info = {"examples": len(y), "rules_accuracy": rules_acc, "learned_accuracy": learned_acc,
                            "use_learned": use, "trained": time.strftime("%Y-%m-%d %H:%M")}
        self.sorter = tree if use else None
        (DATA / "sorter.pkl").write_bytes(pickle.dumps({"tree": tree, "info": self.sorter_info}))
        return self.sorter_info

    # ------------------------------------------------------------------ 4. OCR router
    def record_ocr(self, quality, tesseract_conf, covered=True):
        """covered: Tesseract's lines covered enough of the page's writing (P.MIN_COVER)."""
        if self.readonly:
            return
        _append_jsonl(DATA / "ocr_outcomes.jsonl", [{"quality": quality, "tesseract_conf": round(tesseract_conf, 1),
                                                      "covered": covered, "time": time.strftime("%Y-%m-%d %H:%M:%S")}])
        self.train_router()

    def train_router(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        rows = {}
        for r in _read_jsonl(DATA / "ocr_outcomes.jsonl"):  # the same page seen twice counts once
            rows[tuple(round(v, 3) for v in _router_vec(r["quality"]))] = \
                r["tesseract_conf"] >= P.TESSERACT_GOOD_ENOUGH and r.get("covered", True)
        X, y = np.array(list(rows.keys())), np.array(list(rows.values()))
        router, info = None, {"examples": len(y), "active": False, "tesseract_ok": int(y.sum()) if len(y) else 0}
        if len(y) >= 10 and 0 < y.sum() < len(y):
            router = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced")).fit(X, y)
            info["active"] = True
        self.router, self.router_info = router, info  # swapped in one go: reading threads may be using the router
        return self.router_info

    def skip_tesseract(self, quality):
        if self.router is None or self.exploring:
            return False
        model = self.router[-1]
        p_ok = self.router.predict_proba([_router_vec(quality)])[0][list(model.classes_).index(True)]
        return p_ok < SKIP_IF_BELOW

    # ------------------------------------------------------------------ 1. corrections
    def save_feedback(self, filename, result, correct_type, corrected_text):
        if self.readonly:
            return ["Teaching is switched off in the online demo, so one visitor can't change results for everyone else."]
        _append_jsonl(DATA / "feedback.jsonl", [{
            "time": time.strftime("%Y-%m-%d %H:%M:%S"), "file": filename, "page": result["page"],
            "signals": result["signals"], "predicted_type": result["type"], "correct_type": correct_type,
            "text_before": result["final_text"], "text_after": corrected_text}])
        learned = []
        if result.get("ocr") and corrected_text.strip() != result["final_text"].strip():
            fixes = self.learn_fixes(result["final_text"], corrected_text)
            learned.append(f"{len(fixes)} new word fix(es): " + ", ".join(fixes[:6]) if fixes
                           else "text saved (no one-word spelling fixes to learn from it)")
        if correct_type != result["type"]:
            i = self.train_sorter()
            learned.append(f"page sorter retrained on {i['examples']} pages: learned {i['learned_accuracy']:.0%} vs "
                           f"rules {i['rules_accuracy']:.0%} -> using {'the learned sorter' if i['use_learned'] else 'the rules'}")
        return learned or ["saved - nothing new to learn (it was already right)"]

    # ------------------------------------------------------------------ 5. history, 6. cache
    def version(self):
        """Changes whenever the system learns something that can change results (so old cached results expire)."""
        return (f"v{P.VERSION}-fixes{len(self.fixes)}-fb{len(_read_jsonl(DATA / 'feedback.jsonl'))}"
                f"-sorter{self.sorter is not None}")

    def cache_key(self, data, settings):
        h = hashlib.sha256(data)
        h.update(json.dumps(settings, sort_keys=True).encode())
        h.update(self.version().encode())
        return h.hexdigest()[:24]

    def cache_get(self, key):
        if self.readonly:
            return None
        path = DATA / "cache" / f"{key}.json"
        if not path.exists():
            return None
        results = json.loads(path.read_text(encoding="utf-8"))
        for r in results:
            png = DATA / "cache" / f"{key}_p{r['page']}.png"
            if r.get("ocr") and png.exists():
                r["ocr"]["_cleaned_png"] = png.read_bytes()
        return results

    def cache_put(self, key, results):
        if self.readonly:
            return
        (DATA / "cache" / f"{key}.json").write_text(json.dumps(P.to_json_ready(results), ensure_ascii=False))
        for r in results:
            if r.get("ocr") and r["ocr"].get("_cleaned_png"):
                (DATA / "cache" / f"{key}_p{r['page']}.png").write_bytes(r["ocr"]["_cleaned_png"])

    def log(self, filename, results, settings):
        if self.readonly:
            return
        _append_jsonl(DATA / "history.jsonl", [{
            "time": time.strftime("%Y-%m-%d %H:%M:%S"), "file": filename, "page": r["page"], "type": r["type"],
            "route": r["route"], "confidence": r["ocr"]["confidence"] if r.get("ocr") else 100.0,
            "seconds": r["seconds"], "mode": settings.get("mode")} for r in results])

    def stats(self):
        hist = _read_jsonl(DATA / "history.jsonl")
        ocr = [h for h in hist if any("OpenCV" in s for s in h["route"])]
        return {"corrections": len(_read_jsonl(DATA / "feedback.jsonl")), "word_fixes": len(self.fixes),
                "sorter": self.sorter_info, "router": self.router_info, "pages_processed": len(hist),
                "avg_seconds_ocr_page": float(np.mean([h["seconds"] for h in ocr])) if ocr else None,
                "cached_documents": len(list((DATA / "cache").glob("*.json")))}


def practice(folder, learner):
    """Process every document in a folder once (always trying Tesseract) to collect experience."""
    learner.exploring = True
    files = [f for f in sorted(Path(folder).iterdir()) if f.suffix.lower() in {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}]
    for f in files:
        doc = P.open_document(f.read_bytes(), f.name)
        results = [P.process_page(page, i, "Auto", "auto", learner=learner) for i, page in enumerate(doc, 1)]
        learner.log(f.name, results, {"mode": "Auto (practice)"})
        print(f"  practised on {f.name}: " + ", ".join(r["type"] for r in results))
    learner.exploring = False


if __name__ == "__main__":
    L = Learner()
    if "--practice" in sys.argv:
        rest = [a for a in sys.argv[1:] if a != "--practice"]
        practice(rest[0] if rest else SAMPLES, L)
    s = L.train_sorter()
    r = L.train_router()
    print(f"\nPage sorter: {s['examples']} labelled pages | rules {s['rules_accuracy']:.1%} | learned tree "
          f"{s['learned_accuracy']:.1%} (fair test) -> using {'LEARNED SORTER' if s['use_learned'] else 'RULES'}")
    print(f"OCR router:  {r['examples']} pages seen, Tesseract was enough on {r['tesseract_ok']} -> "
          f"{'ACTIVE (skips Tesseract on pages like the hard ones)' if r['active'] else 'still learning (needs 10+ pages incl. easy and hard ones)'}")
    print(f"Word fixes:  {len(L.fixes)} learned" + (": " + ", ".join(f"{k}→{v['to']}" for k, v in list(L.fixes.items())[:8]) if L.fixes else ""))
    st = L.stats()
    print(f"History:     {st['pages_processed']} pages processed, {st['corrections']} corrections saved")
