"""
translate.py - step 6: translate every page with a local AI model (free, private, works offline).

How a page is translated:
  1. Parts    - the page's final text is cut into parts: a PDF paragraph, or a line of a scan. Lines of a scan
                that belong to one paragraph (a line that runs on, with the next line just below it) are joined first,
                so the model sees whole sentences.
  2. Skip     - parts already in the target language, and parts with no words (numbers, amounts, dates, codes),
                are kept exactly as they are: no AI needed, no time spent. A part mostly in the target language
                that holds a whole sentence in another language gets only that sentence translated.
  3. Reuse    - every good translation is saved in data/translations.jsonl, so the same text is never translated
                twice (forms and invoices repeat "Name", "Date", "Total" a lot).
  4. Translate - TranslateGemma 4B through Ollama, on this computer (local_ai.py), a few parts at a time.
  5. Check    - every number in the original must still be in the translation (amounts, dates and ID numbers
                must never change). If one is missing it tries once more; if it is still missing, the part is
                flagged for a person to check.
  6. Correct  - in the demo screen a person can type their own translation of any part. It is saved too, and
                from then on always used instead of the AI's, whenever the same text comes up (in any document).

From the terminal:
    python src/translate.py sample_12.pdf             translate a sample (or any file) into English and print it
    python src/translate.py FILE --to hi              into Hindi (en, hi, ta, zh, fr, es, de, ...)
"""

import json
import re
import sys
import time
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_ai as L  # noqa: E402
import pipeline as P  # noqa: E402
from learning import DATA, PUBLIC, SHARED, read_jsonl, write_whole  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
# code -> (name, code TranslateGemma expects)
LANGS = {"en": ("English", "en"), "hi": ("Hindi", "hi"), "ta": ("Tamil", "ta"), "zh": ("Chinese", "zh-Hans"),
         "fr": ("French", "fr"), "es": ("Spanish", "es"), "de": ("German", "de"), "it": ("Italian", "it"),
         "pt": ("Portuguese", "pt"), "nl": ("Dutch", "nl"), "bn": ("Bengali", "bn"), "mr": ("Marathi", "mr"),
         "te": ("Telugu", "te"), "kn": ("Kannada", "kn"), "ml": ("Malayalam", "ml"), "gu": ("Gujarati", "gu"),
         "ur": ("Urdu", "ur"), "ar": ("Arabic", "ar"), "ru": ("Russian", "ru"), "ja": ("Japanese", "ja"),
         "ko": ("Korean", "ko")}
TARGETS = ["en", "hi", "ta", "zh", "fr", "es", "de"]  # offered in the demo screen
PROMPT_VERSION = 1  # bump when the prompt changes, so translations made with the old prompt are not reused
# The prompt format TranslateGemma was trained with (from its model page; note the two blank lines)
PROMPT = ("You are a professional {sl} ({sc}) to {tl} ({tc}) translator. Your goal is to accurately convey the "
          "meaning and nuances of the original {sl} text while adhering to {tl} grammar, vocabulary, and cultural "
          "sensitivities.\nProduce only the {tl} translation, without any additional explanations or commentary. "
          "Please translate the following {sl} text into {tl}:\n\n\n{text}")
SENTENCE_END = tuple(".।?!:;。！？")
LONG_LINE = 8          # words; a scan line this long that doesn't end a sentence continues on the next line
LONG_IN = {"Tamil": 5}  # ... in Tamil, 5 words: its words are about 1.7x as long (8.5 letters a word vs 5.0 in English
                       # and 4.2 in Hindi, on the test set's scans), so a wrapped Tamil line has only 5-6 of them
ZERO_WIDTH = "\u200c\u200d"   # joiners OCR leaves after Tamil and Hindi letters: no part of how a line ends
PIECES = "  "          # a scan line read in separate pieces (a table row, a form line) has them joined by two spaces
MAX_PART = 1200        # characters; longer paragraphs are cut, so one request never gets huge
JOIN_GAP = 1.0         # line heights: a scan line that continues a paragraph starts at most this far below the last
TALLER = 1.2           # a scan line more than 1.2x as tall as the line above starts something new (a title): on the
                       # test set's scans a wrapped line is at most 1.09x as tall as the one above it, a title 1.31x
LONE_MARKS = re.compile(r"^(?:[.,·*|'`]+\s+)+|(?:\s+[.,·*|'`…]+)+$")   # specks OCR read as marks, alone at an end
CODE = re.compile(r"^[\w./@:+#%₹$€£-]*\d[\w./@:+#%₹$€£-]*$")  # one word containing a digit: ID, amount, date
WORKERS = 4            # parts translated at the same time (local_ai.start lets Ollama answer 4 at once)


def name(code):
    return LANGS.get(code, (code, code))[0]


def runs_on(a, b):
    """Whether scan line b can carry on line a's paragraph by where the two sit: b starts just below a (at most
    JOIN_GAP line heights lower), they overlap side to side (same column, same picture) and b is not in clearly
    bigger letters (TALLER). Lines without a box (results saved by older versions) are judged by their words alone."""
    if not (a.get("box") and b.get("box")):
        return True
    (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = a["box"], b["box"]
    h = max(1, ay1 - ay0)
    return -h / 2 <= by0 - ay1 <= JOIN_GAP * h and bx0 < ax1 and bx1 > ax0 and by1 - by0 <= TALLER * h


def long_line(text):
    """A scan line long enough to be part of a paragraph: LONG_LINE words (LONG_IN for a line mostly in a script with
    long words). A mark standing alone ("-", "/", "|") is not a word."""
    words = sum(any(c.isalnum() for c in w) for w in text.split())
    letters = [P.script_of(c) for c in text if not c.isspace()]
    need = min([LONG_LINE] + [n for script, n in LONG_IN.items() if letters.count(script) > len(letters) / 2])
    return words >= need


def parts_of(segments):
    """Cut a page's lines into parts to translate: [{"text", "segments": [line indexes]}]. A mark standing alone at
    the start or end of a scan line (a speck OCR read as "." or "*") is left out of the text to translate, so it
    neither goes into the translation nor looks like the end of a sentence."""
    parts = []
    for i, s in enumerate(segments):
        scan = s["source"] != "PDF text"
        text = (LONE_MARKS.sub("", s["text"]) if scan else s["text"]).strip()
        if not text:
            continue
        prev = parts[-1] if parts else None
        if (prev and prev["scan"] and scan and len(prev["text"]) < MAX_PART
                and long_line(prev["last"]) and not prev["last"].rstrip(ZERO_WIDTH).endswith(SENTENCE_END)
                and PIECES not in prev["last"] and PIECES not in text   # table rows and form lines stand alone
                and runs_on(segments[prev["segments"][-1]], s)):
            prev["text"] += " " + text   # the scan line before ran on into this one: same paragraph
            prev["segments"].append(i)
            prev["last"] = text
        else:
            parts.append({"text": text, "segments": [i], "scan": scan, "last": text})
    return [{"text": p["text"], "segments": p["segments"]} for p in parts]


INDIC_CJK = {"Devanagari": "hi", "Tamil": "ta", "Chinese": "zh"}


def part_language(text, page_langs):
    """Language of one part. Short parts (labels, names) are too short for a language detector, so:
    any Hindi/Tamil/Chinese letters decide it; otherwise the page's Latin-script language; otherwise English."""
    code = P.detect_language(text).split("+")[0]   # "hi+en" (Hindi with English words) -> Hindi
    if code != "-":
        return code
    scripts = Counter(P.script_of(c) for c in text)
    other = [(n, INDIC_CJK[s]) for s, n in scripts.items() if s in INDIC_CJK and n >= 2]
    if other:                                       # "नाम: Kavya" -> Hindi
        return max(other)[1]
    if scripts["Latin"]:
        latin = [c for c in page_langs if c not in INDIC_CJK.values()]
        if len(latin) > 1:                          # several on the page: the one this short text is closest to
            return closest_language(text, latin) or latin[0]
        return latin[0] if latin else "en"          # "Total" on a French page -> French; on a Hindi page -> English
    return "-"


def closest_language(text, candidates):
    """Which of the page's languages a short text is in ("Couleur : blanc mat" on a French/Spanish/German page ->
    French). Choosing among a few known languages works on far less text than detecting one from scratch.
    None when the detector gives none of them a chance."""
    words = P.real_words(text)
    if not words:
        return None
    from langdetect import DetectorFactory, detect_langs
    DetectorFactory.seed = 0
    try:
        chance = {x.lang: x.prob for x in detect_langs(" ".join(words))}
    except Exception:  # noqa: BLE001  langdetect gives up on some texts
        return None
    best = max(candidates, key=lambda c: chance.get(c, 0.0))
    return best if chance.get(best, 0.0) > 0 else None


def nothing_to_translate(text):
    """No words at all, or a single code/number/e-mail/web address: nothing a translator should touch."""
    t = text.strip()
    if not any(ch.isalpha() for ch in t):
        return True
    return " " not in t and bool(CODE.match(t) or "@" in t or t.lower().startswith(("http", "www.")))


SENTENCES = re.compile(r"(?<=[.!?।。！？])(\s+)")   # a sentence's end mark and the space after it


def mixed_sentences(text, page_langs, target):
    """A part mostly in the target language can still hold a whole sentence in another one ("... the Indore store.
    कृपया डिलीवरी 5 दिसंबर से पहले करें। Please call before delivery."). Then: [(piece, language to translate it
    from, or None to keep it)], its sentences and the spaces between them, in order. Otherwise None: the part is kept
    whole."""
    pieces = SENTENCES.split(text)   # [sentence, space, sentence, ...]
    if len(pieces) < 3:
        return None
    out = []
    for k, piece in enumerate(pieces):
        src = part_language(piece, page_langs) if k % 2 == 0 and not nothing_to_translate(piece) else "-"
        out.append((piece, src if src not in ("-", target) else None))
    return out if any(src for _, src in out) else None


def _fill(part, k, out, how, flag):
    """Put a translation into a part (k None), or into piece k of a part that mixes languages."""
    if k is None:
        part["translation"], part["how"] = out, how
    else:
        part["out"][k] = out
        part["hows"].append(how)
    if flag:
        part["flag"] = flag


def numbers(text):
    """The numbers in a text, written the same way: any script's digits -> 0-9, grouping/decimal marks dropped
    (so ₹1,25,000 == 125,000 and 241.50 == 241,50)."""
    t = "".join(str(unicodedata.digit(c)) if c.isdigit() else c for c in text)
    return Counter(re.sub(r"\D", "", m) for m in re.findall(r"\d(?:[\d,.]*\d)?", t))


def numbers_kept(original, translation):
    return not (numbers(original) - numbers(translation))


NUMBER_LOST = "a number in the original is missing from the correction - check by hand"


def flag_list(parts):
    return [f"“{p['text'][:50]}…”: {p['flag']}" for p in parts if p.get("flag")]


class Translator:
    def __init__(self, model=L.TRANSLATE_MODEL, use_saved=True):
        self.model = model
        self.path = DATA / "translations.jsonl"
        self.use_saved = use_saved
        self.saved = {}         # the AI's checked translations: (model, prompt version, from, to, text) -> translation
        self.corrections = {}   # a person's own translations: (from, to, text) -> translation, always used first
        if use_saved:
            for row in read_jsonl(self.path):   # later lines win: the newest correction of a text counts
                try:
                    if row.get("by") == "person":
                        self.corrections[(row["from"], row["to"], row["text"])] = row["translation"]
                    else:
                        self.saved[(row["model"], row["v"], row["from"], row["to"], row["text"])] = row["translation"]
                except (KeyError, TypeError):  # a line missing a value (damaged or edited by hand): skipped
                    continue

    def _key(self, text, src, tgt):
        return (self.model, PROMPT_VERSION, src, tgt, text)

    def correct(self, text, src, tgt, translation):
        """Save a person's own translation of one part: from now on it is used instead of the AI's, also in other
        documents. Visitors (online demo, shared link) only change their own screen: nothing is kept for others."""
        if PUBLIC or SHARED or not self.use_saved:
            return
        self.corrections[(src, tgt, text)] = translation
        DATA.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:   # "model"/"v" too: an older copy of this reader skips it
            f.write(json.dumps({"by": "person", "model": "person", "v": 0, "from": src, "to": tgt, "text": text,
                                "translation": translation, "time": time.strftime("%Y-%m-%d %H:%M:%S")},
                               ensure_ascii=False) + "\n")

    def forget(self, src, tgt, text):
        """Take back a person's translation of a text: from then on the AI's translation is used for it again.
        True when there was one to forget. The file is written again in one go (a damaged line in it is dropped)."""
        if PUBLIC or SHARED or not self.use_saved or self.corrections.pop((src, tgt, text), None) is None:
            return False
        keep = [row for row in read_jsonl(self.path) if not (
            row.get("by") == "person" and (row.get("from"), row.get("to"), row.get("text")) == (src, tgt, text))]
        write_whole(self.path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in keep))
        return True

    def correct_page(self, page, edits):
        """A person corrected parts of a translated page (from translate_page): edits = {part index: their
        translation}. The page is updated (the same text elsewhere on the page too), the numbers are checked again,
        and each correction is saved for next time."""
        for i, new in edits.items():
            src, text = page["parts"][i]["from"], page["parts"][i]["text"]
            for j, p in enumerate(page["parts"]):
                if j == i or (j not in edits and (p["from"], p["text"]) == (src, text)):
                    p["translation"], p["how"] = new, "corrected by a person"
                    p.pop("flag", None)
                    if not numbers_kept(text, new):
                        p["flag"] = NUMBER_LOST
            self.correct(text, src, page["to"], new)
        page["text"] = "\n".join(p["translation"] for p in page["parts"])
        page["flags"] = flag_list(page["parts"])
        return page

    def _save(self, key, translation):
        self.saved[key] = translation
        if PUBLIC or SHARED or not self.use_saved:  # online demo or shared link: nothing is stored
            return
        DATA.mkdir(parents=True, exist_ok=True)
        model, v, src, tgt, text = key
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"model": model, "v": v, "from": src, "to": tgt, "text": text,
                                "translation": translation}, ensure_ascii=False) + "\n")

    def ai_translate(self, text, src, tgt):
        """Ask the model, check the numbers, retry once if needed. Returns (translation, flag or None)."""
        sl, sc = LANGS.get(src, (src, src))
        tl, tc = LANGS.get(tgt, (tgt, tgt))
        prompt = PROMPT.format(sl=sl, sc=sc, tl=tl, tc=tc, text=text)
        limit = min(4096, 64 + 3 * len(text))   # far more than a real translation needs; stops a runaway answer
        first, problem = None, None
        for temperature, seed in ((0.0, 0), (0.3, 7)):   # second try: a little variation
            try:
                out, why = L.chat(prompt, self.model, max_tokens=limit, temperature=temperature, seed=seed)
            except RuntimeError as e:
                return text, f"not translated ({e}) - original kept"
            if not out:
                continue
            if why == "length":
                problem = problem or "the translation was cut off (too long) - check by hand"
            elif not numbers_kept(text, out):
                problem = problem or "a number in the original is missing from the translation - check by hand"
            else:
                return out, None
            first = first or out
        if first:
            return first, problem
        return text, "the AI gave no translation - original kept"

    def translate_page(self, result, target, progress=None):
        """Translate one page result (from pipeline.process_page). progress(fraction) is called as parts finish."""
        t0 = time.time()
        langs = result.get("languages", [])
        parts = []
        for p in parts_of(result.get("segments", [])):
            src = part_language(p["text"], langs)
            how = ("kept: no words to translate" if nothing_to_translate(p["text"]) else
                   "kept: language unclear" if src == "-" else
                   f"kept: already {name(target)}" if src == target else None)
            part = {"from": src, "text": p["text"], "segments": p["segments"],
                    "translation": p["text"] if how else None, "how": how}
            if how == f"kept: already {name(target)}" and (mixed := mixed_sentences(p["text"], langs, target)):
                part.update(translation=None, how=None, mixed=mixed)   # its sentences in another language are translated
            parts.append(part)
        for p in parts:  # a person's own translation comes first, also for parts the AI would keep as they are
            fix = self.corrections.get((p["from"], target, p["text"]))
            if fix is not None:
                p["translation"], p["how"] = fix, "reused: a person's correction"
                p.pop("mixed", None)
                if not numbers_kept(p["text"], fix):
                    p["flag"] = NUMBER_LOST
        todo = {}  # identical texts on a page are translated once: key -> [(part, its piece number or None)]
        for p in parts:
            if p["how"] is not None:
                continue
            if "mixed" in p:
                p["out"], p["hows"] = [piece for piece, _ in p["mixed"]], []
                texts = [(k, piece, src) for k, (piece, src) in enumerate(p["mixed"]) if src]
            else:
                texts = [(None, p["text"], p["from"])]
            for k, text, src in texts:
                key = self._key(text, src, target)
                if key in self.saved:
                    _fill(p, k, self.saved[key], "reused", None)
                else:
                    todo.setdefault(key, []).append((p, k))
        if todo:
            with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                jobs = {pool.submit(self.ai_translate, key[4], key[2], key[3]): key for key in todo}
                for n, job in enumerate(as_completed(jobs), 1):
                    key = jobs[job]
                    out, flag = job.result()
                    if flag is None:
                        self._save(key, out)
                    for p, k in todo[key]:
                        _fill(p, k, out, "AI", flag)
                    if progress:
                        progress(n / len(todo))
        for p in parts:   # a part that mixes languages: its pieces put back together, in their order
            if p.pop("mixed", None) is not None:
                p["translation"] = "".join(p.pop("out"))
                p["how"] = "AI" if "AI" in p.pop("hows") else "reused"
        return {"to": target, "model": self.model, "parts": parts,
                "text": "\n".join(p["translation"] for p in parts), "flags": flag_list(parts),
                "seconds": round(time.time() - t0, 1)}


def counts(page_translations):
    """How many parts were translated by AI / reused / kept / corrected by a person, over translate_page results."""
    c = Counter(p["how"].split(":")[0] for t in page_translations for p in t["parts"])
    return {"AI": c["AI"], "reused": c["reused"], "kept": c["kept"], "corrected": c["corrected by a person"]}


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Translate a document (a file, or the name of a sample) with the local AI.")
    ap.add_argument("file", help="a PDF or picture, or a sample's name such as sample_12.pdf")
    ap.add_argument("--to", default="en", choices=list(LANGS), help="target language (default: en)")
    opts = ap.parse_args()
    path = Path(opts.file) if Path(opts.file).exists() else ROOT / "samples" / opts.file
    if not path.is_file():
        print(f"No such file: {opts.file}")
        return
    ok, msg = L.status()
    if not ok:
        print(msg)
        return
    from learning import Learner
    target, data, learner = opts.to, path.read_bytes(), Learner()
    settings = {"mode": "Auto", "lang": "auto", "ai_reread": False}
    key = learner.cache_key(data, settings)
    results = learner.cache_get(key)
    if results is None:
        try:
            doc = P.open_document(data, path.name)
        except P.DocumentError as e:
            print(f"{path.name}: {e}")
            return
        results = P.process_pages(list(doc), learner=learner, workers=P.READ_WORKERS)
        learner.cache_put(key, results)
    translator, done = Translator(), []
    for r in results:
        t = translator.translate_page(r, target)
        done.append(t)
        c = counts([t])
        print(f"\n=== Page {r['page']} ({', '.join(map(name, r['languages'])) or '-'} -> {name(target)}): "
              f"{t['seconds']} s, {c['AI']} part(s) by AI, {c['reused']} reused, {c['kept']} kept ===")
        print(t["text"])
        for fl in t["flags"]:
            print("  ⚠", fl)
    print(f"\nTotal: {sum(t['seconds'] for t in done):.1f} s for {len(done)} page(s)")


if __name__ == "__main__":
    main()
