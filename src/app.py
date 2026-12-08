"""
app.py - the demo screen: try the pipeline on any document and see what it does, page by page.

Start it from the project folder:   streamlit run src/app.py     (opens http://localhost:8501)
"""

import csv
import hmac
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

SRC = Path(__file__).resolve().parent
# Streamlit Community Cloud puts the new files in place after a push but keeps the modules it had already imported, so
# a new app.py could run with an old learning.py (ImportError). If one of our files changed since it was imported:
# import them all again, and empty the caches (models and results made by the old code).
OWN = ("pipeline", "local_ai", "summary", "learning", "translate")
CODE_STAMP = tuple((SRC / f"{name}.py").stat().st_mtime for name in OWN)
if "pipeline" in sys.modules and getattr(sys.modules["pipeline"], "CODE_STAMP", None) != CODE_STAMP:
    for name in OWN:
        sys.modules.pop(name, None)
    st.cache_data.clear()
    st.cache_resource.clear()
sys.path.insert(0, str(SRC))
import local_ai as LAI  # noqa: E402
import pipeline as P  # noqa: E402
import summary as S  # noqa: E402
import translate as T  # noqa: E402
from learning import PUBLIC, SHARED, Learner  # noqa: E402

P.CODE_STAMP = CODE_STAMP  # the version of our files this process now runs (compared on the next run)

ROOT = Path(__file__).resolve().parent.parent
MAX_PAGES = int(os.environ.get("MAX_PAGES", "10" if PUBLIC else "0"))  # 0 = no limit
SAMPLES = ROOT / "samples"
TYPES = ["text", "table", "scanned", "mixed", "image", "blank"]
# the test samples, plus the 50-page bundle (src/make_bundle.py) for trying a big upload
SAMPLE_FILES = {p.name: p for p in sorted(SAMPLES.glob("sample_*"))}
SAMPLE_FILES.update({p.name: p for p in sorted((SAMPLES / "big").glob("*.pdf"))})
BUNDLE_NOTE = ("50 pages of every kind in one file: text, tables, scans and photocopies (clean to poor), a phone "
               "photo, handwriting, blank and sideways pages, 7 languages. Shows how the pipeline copes with a big "
               "upload; takes about 3 minutes." + (f" Online, only its first {MAX_PAGES} pages are read." if MAX_PAGES else ""))
TYPE_ICON = {"text": "📝", "table": "📊", "scanned": "🖨️", "mixed": "🧩", "blank": "⬜", "image": "🖼️"}
LANG_NAME = {"en": "English", "hi": "Hindi", "ta": "Tamil", "zh": "Chinese", "fr": "French", "es": "Spanish",
             "de": "German", "-": "-"}
MODES = {"Auto": "Auto ladder (recommended)", "Tesseract": "Tesseract only (fastest)",
         "PaddleOCR": "PaddleOCR only (AI)"}

st.set_page_config(page_title="Document AI Pipeline", page_icon="📄", layout="wide")

SHARE_CODE = os.environ.get("SHARE_CODE", "")
if SHARED and SHARE_CODE and not st.session_state.get("code_ok"):  # shared link: only people with the code get in
    st.title("📄 Document AI Pipeline")
    code = st.text_input("Access code", type="password", help="The person who sent you the link has it.")
    if hmac.compare_digest(code.strip(), SHARE_CODE):
        st.session_state["code_ok"] = True
        st.rerun()
    if code:
        st.error("That code isn't right.")
    st.stop()


@st.cache_resource
def get_learner():
    return Learner()


@st.cache_resource
def get_translator():
    return T.Translator()


@st.cache_data
def answer_key():
    """Page types of the test samples (samples/labels.csv) and of the 50-page bundle (samples/big/labels.csv)."""
    key, notes, pages = {}, {}, {}
    for path in (SAMPLES / "labels.csv", SAMPLES / "big" / "labels.csv"):
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key[(r["file"], int(r["page"]))] = r["page_type"]
                notes.setdefault(r["file"], r.get("notes") or BUNDLE_NOTE)
                pages[r["file"]] = pages.get(r["file"], 0) + 1
    return key, notes, pages


@st.cache_data(max_entries=200)  # page pictures for the screen; capped so many big uploads can't fill the memory
def render(data: bytes, name: str, number: int, dpi=110):
    return P.open_document(data, name)[number - 1].get_pixmap(dpi=dpi).tobytes("png")


def lang_label(codes):
    return ", ".join(LANG_NAME.get(c, c) for c in codes) or "-"


learner = get_learner()
key, notes, page_counts = answer_key()
# The local AI model for summaries and re-reading hard pages (Qwen3-VL through Ollama, see local_ai.py)
if PUBLIC:
    ai_ok, ai_msg = False, "Local AI is switched off in this online demo (it needs a few GB of memory)."
else:
    ai_ok, ai_msg = LAI.status(LAI.ASSISTANT_MODEL)

# ----------------------------------------------------------------- header + the chain
st.title("📄 Document AI Pipeline")
st.caption("Sorts every page, reads text, tables, scans and handwriting, checks its own work, summarises and "
           "translates. Free, and the AI runs on your own computer.")
steps = [("1 Intake", True), ("2 Sort pages", True), ("3 Extract + OCR ladder", True), ("4 Confidence", True),
         ("5 Language", True), ("6 Translate", "local AI"), ("7 Rebuild layout", False), ("8 Output", True),
         ("+ Learning", True), ("+ Summary", True)]
st.markdown(" → ".join(f":green-badge[{s}]" if done is True else f":blue-badge[{s} · {done}]" if done
                       else f":gray-badge[{s} · later]" for s, done in steps))
if PUBLIC:
    st.info(f"🌐 **Online demo.** Files you upload are read on a server (Streamlit Community Cloud, USA) and are "
            f"**not kept** after processing. Please don't upload confidential or personal documents. "
            f"Up to {MAX_PAGES} pages and 25 MB per file. The first scanned page can take up to a minute "
            f"while the AI reader loads.")
if SHARED:
    st.info("🔗 **Shared from the owner's computer**, with every feature. Files you upload are read on that computer "
            "and **not kept**, and nothing you do changes the system. Please don't upload confidential or personal "
            "documents.")

# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("1. Your document")
    up = st.file_uploader("Upload a PDF, a scan or a phone photo", type=["pdf", "png", "jpg", "jpeg", "tif", "tiff"])
    files = list(SAMPLE_FILES)
    with st.expander("No file at hand? Try a test sample"):
        pick = st.selectbox("Test sample", ["-"] + files, label_visibility="collapsed",
                            format_func=lambda f: "Choose a sample..." if f == "-" else f"{f}  ({page_counts.get(f, 1)} p)")
        if pick != "-":
            st.caption(notes.get(pick, "") + (" (Remove your upload above to use this sample.)" if up else ""))
    if up:
        name, data = up.name, up.getvalue()
    elif pick != "-":
        name, data = pick, SAMPLE_FILES[pick].read_bytes()
    else:
        name, data = None, b""

    st.header("2. Settings")
    mode = st.radio("OCR for scanned pages", list(MODES), format_func=MODES.get,
                    help="Auto: Tesseract first (fast); if unsure, PaddleOCR re-reads the page; lines still unsure "
                         "go to the TrOCR handwriting model. The router learns which pages to send straight to PaddleOCR.")
    ocr_lang = st.selectbox("OCR language", ["auto", "eng", "hin", "tam", "chi_sim"],
                            format_func=lambda c: {"auto": "Auto-detect", **P.LANG_NAMES}.get(c, c))
    ai_reread = st.checkbox("Let the local AI re-read pages that are still unsure", value=ai_ok, disabled=not ai_ok,
                            help="Free, on this computer: the Qwen3-VL model reads the page picture when the OCR "
                                 "readers are below 75% sure. It takes longer, so it is used only for those pages.")
    if not ai_ok:
        st.caption(ai_msg)
    run = st.button("▶ Run pipeline", type="primary", width="stretch", disabled=not name)

    st.header("3. What it has learned")
    s = learner.stats()
    c = st.columns(2)
    c[0].metric("Corrections", s["corrections"])
    c[1].metric("Word fixes", s["word_fixes"])
    c[0].metric("Pages seen", s["pages_processed"])
    c[1].metric("Cached docs", s["cached_documents"])
    so, ro = s["sorter"], s["router"]
    if so:
        st.caption(f"**Page sorter:** using {'the learned model' if so['use_learned'] else 'the hand-written rules'} "
                   f"(rules {so['rules_accuracy']:.0%} vs learned {so['learned_accuracy']:.0%} on {so['examples']} pages)")
    st.caption(f"**OCR router:** {'active' if ro.get('active') else 'still learning'} - "
               f"learned from {ro.get('examples', 0)} OCR pages")
    if learner.readonly:
        st.caption("Learning is read-only for visitors: their files and corrections are never saved.")
    if s["avg_seconds_ocr_page"]:
        st.caption(f"**Average time per OCR page so far:** {s['avg_seconds_ocr_page']:.1f} s")
    if learner.fixes and not SHARED:  # the owner's word fixes may come from their own documents
        with st.expander("Learned word fixes"):
            for wrong, fix in list(learner.fixes.items()):
                cc = st.columns([3, 1])
                cc[0].write(f"`{wrong}` → `{fix['to']}` ({fix['times']}x)")
                if not learner.readonly and cc[1].button("forget", key=f"forget_{wrong}"):
                    learner.forget_fix(wrong)
                    st.rerun()

# ----------------------------------------------------------------- nothing picked yet: a short welcome
if not name:
    st.markdown("#### 👈 Start by uploading a document in the sidebar")
    st.caption("A PDF, a scan or a phone photo. No file at hand? Open “Try a test sample” there.")
    w = st.columns(3)
    w[0].markdown("**🗂️ Sort and read**  \nEvery page is sorted (text, table, scan, photo, blank) and read with the "
                  "right tool: exact text from digital PDFs, an OCR ladder for scans, photos and handwriting.")
    w[1].markdown("**✅ Check**  \nEvery result has a confidence score. Unsure pages are flagged for a person, and "
                  "the corrections people make are learned for next time.")
    w[2].markdown("**🌐 Summarise and translate**  \nA quick summary, an AI summary and translation into 7 languages, "
                  "with every number checked. The AI runs on your own computer.")
    st.stop()


def run_from_main():
    st.session_state["run_now"] = True


# ----------------------------------------------------------------- run (with cache)
settings = {"mode": mode, "lang": ocr_lang, "ai_reread": ai_reread}
store = st.session_state.setdefault("runs", {})
run_key = f"{name}|{len(data)}|{mode}|{ocr_lang}|{ai_reread}"
if run or st.session_state.pop("run_now", False):
    ckey = learner.cache_key(data, settings)
    t0 = time.time()
    results = learner.cache_get(ckey)
    from_cache = results is not None
    note = ""
    if not from_cache:
        doc = P.open_document(data, name)
        pages = list(doc)[:MAX_PAGES] if MAX_PAGES else list(doc)
        if len(pages) < len(doc):
            note = f"Only the first {len(pages)} of {len(doc)} pages were processed (online demo limit)."
        bar = st.progress(0.0, text=f"Reading {len(pages)} page(s): sorting, extracting, reading...")
        # on a computer 4 pages are read at the same time (threads); the online demo has too little memory for it
        results = P.process_pages(pages, mode, ocr_lang, ai_reread, learner, workers=1 if PUBLIC else P.READ_WORKERS,
                                  progress=lambda done, total: bar.progress(
                                      done / total, text=f"{done} of {total} pages done: sorting, extracting, reading..."))
        bar.empty()
        for r in results:  # the whole document, start to end (pages read at the same time overlap)
            r["run_seconds"] = round(time.time() - t0, 1)
        learner.cache_put(ckey, results)
        learner.log(name, results, settings)
    st.session_state["run_id"] = st.session_state.get("run_id", 0) + 1
    store[run_key] = {"results": results, "cached": from_cache, "wall": time.time() - t0, "note": note}
    while len(store) > 5:  # keep the last 5 runs: a long session with many big uploads must not fill the memory
        store.pop(next(iter(store)))
    st.session_state.pop("summary", None)
    st.session_state.pop("ai_summary", None)

def run_time(results):
    """How long the whole document took (older saved results only have each page's own time)."""
    return results[0].get("run_seconds") or sum(r["seconds"] for r in results) if results else 0.0


entry = store.get(run_key)
st.subheader(name)
if not entry:
    cols = st.columns([1, 2])
    cols[0].image(render(data, name, 1), caption="Page 1 preview", width="stretch")
    with cols[1]:
        n_pages = len(P.open_document(data, name))
        st.markdown(f"**{n_pages} page{'s' if n_pages != 1 else ''}**, ready to process. The settings are in the "
                    "sidebar; the defaults suit most documents.")
        st.button("▶ Run pipeline", type="primary", on_click=run_from_main, key="run_main")
    st.stop()
results = entry["results"]
run_id = st.session_state.get("run_id", 0)

# ----------------------------------------------------------------- overview
if entry.get("note"):
    st.warning(entry["note"])
if entry["cached"]:
    st.success(f"⚡ Loaded in {entry['wall']:.2f} s - this exact file was processed before with the same settings "
               f"(first run took {run_time(results):.1f} s).")
is_sample = (name, 1) in key
rows = []
for r in results:
    expected = key.get((name, r["page"]))
    rows.append({
        "Page": r["page"], "Sorted as": f"{TYPE_ICON.get(r['type'], '')} {r['type']}",
        **({"Answer key": expected, "Correct": "✅" if expected == r["type"] else "❌"} if is_sample else {}),
        "Chars": r["signals"]["chars"], "Image cover": f"{r['signals']['image_cover']:.0%}",
        "Tables": len(r["tables"]), "Language": lang_label(r["languages"]),
        "OCR": (r["ocr"]["steps"][-1] if r["ocr"] and r["ocr"]["steps"] else ""),
        "Flags": "⚠️ " + "; ".join(r["flags"]) if r["flags"] else "", "Time (s)": r["seconds"],
    })
m = st.columns(5, border=True)
m[0].metric("Pages", len(results))
if is_sample:
    m[1].metric("Sorted correctly", f"{sum(x['Correct'] == '✅' for x in rows)}/{len(results)}",
                help="Checked against the sample's answer key")
else:
    m[1].metric("Tables found", sum(len(r["tables"]) for r in results))
m[2].metric("Languages", lang_label(sorted({c for r in results for c in r["languages"]})))
m[3].metric("Need review", sum(bool(r["flags"]) and r["type"] != "blank" for r in results))
m[4].metric("Processing time", f"{run_time(results):.1f} s",
            help="From start to end. On a computer 4 pages are read at the same time, so the pages' own times "
                 "(in the table) add up to more than this.")
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
st.download_button("⬇ Download results (JSON)", json.dumps(P.to_json_ready(results), ensure_ascii=False, indent=2),
                   file_name=Path(name).stem + "_results.json", mime="application/json")

# ----------------------------------------------------------------- optional summary
st.divider()
st.subheader("📝 Summary")
b = st.columns([1, 1, 2])
if b[0].button("⚡ Quick summary", width="stretch",
               help="Instant and free: picks out the document type, key facts and key sentences."):
    st.session_state["summary"] = S.summarize(results, name)
if b[1].button("✨ AI summary", width="stretch", disabled=not ai_ok,
               help="A written summary by the local AI (Qwen3-VL), free and on this computer. "
                    "Takes up to a minute." if ai_ok else ai_msg):
    with st.spinner("The local AI is reading the document..."):
        st.session_state["ai_summary"] = LAI.summarize(S.for_ai(results))
if st.session_state.get("summary"):
    sm = st.session_state["summary"]
    st.markdown(f"**Looks like:** {sm['doc_type']}" + (f" - *{sm['title']}*" if sm["title"] else ""))
    st.markdown("\n".join(f"- {x}" for x in sm["overview"]))
    if sm["facts"]:
        st.markdown("**Key facts found:**\n" + "\n".join(f"- {x}" for x in sm["facts"]))
    if sm["personal_data"]:
        st.warning("Contains personal data: " + ", ".join(sm["personal_data"]) +
                   ". (Values not shown. Automatic masking comes in Phase 3a.)")
    if sm["key_sentences"]:
        st.markdown("**Key sentences:**\n" + "\n".join(f"> {x}\n" for x in sm["key_sentences"]))
if st.session_state.get("ai_summary"):
    text, err = st.session_state["ai_summary"]
    if err:
        st.error(f"AI summary failed: {err}")
    else:
        st.markdown("**AI summary** (local AI, on this computer):\n\n" + text)

# ----------------------------------------------------------------- optional translation (local AI)
st.divider()
st.subheader("🌐 Translation (free, on this computer)")
if PUBLIC:
    tr_ok = False
    st.info("Translation uses a local AI model (TranslateGemma, through Ollama) that runs on your own computer, so "
            "it is switched off in this online demo. The README explains the one-time setup on a laptop.")
else:
    tr_ok, tr_msg = LAI.status()
    (st.caption if tr_ok else st.warning)(tr_msg)
tc = st.columns([1, 1, 2])
target = tc[0].selectbox("Translate into", T.TARGETS, format_func=T.name, disabled=not tr_ok)
translate_now = tc[1].button("🌐 Translate", type="primary", width="stretch", disabled=not tr_ok)
tc[2].caption("Text already in that language, and numbers or codes, are kept as they are. Every number is "
              "checked after translation. The first page takes a few seconds longer while the model loads.")
done_tr = st.session_state.setdefault("translations", {})
tkey = f"{run_key}|{target}"
if translate_now:
    translator = get_translator()
    bar = st.progress(0.0, text="Translating...")
    out = {}
    for i, r in enumerate(results):
        def step(fraction, i=i):
            bar.progress(min(1.0, (i + fraction) / len(results)), text=f"Translating page {i + 1} of {len(results)}...")
        step(0.0)
        out[r["page"]] = translator.translate_page(r, target, progress=step)
    bar.empty()
    done_tr[tkey] = out
tr_pages = done_tr.get(tkey)
if tr_pages:
    n = T.counts(tr_pages.values())
    st.success(f"Translated into {T.name(target)} in {sum(t['seconds'] for t in tr_pages.values()):.1f} s: "
               f"{n['AI']} part(s) by AI, {n['reused']} reused from earlier, {n['kept']} kept as they were "
               f"(already {T.name(target)}, or only numbers and codes).")
    flagged = [f"Page {p}: {f}" for p, t in tr_pages.items() for f in t["flags"]]
    if flagged:
        st.warning("Check by hand:\n" + "\n".join(f"- {f}" for f in flagged))
    stem = Path(name).stem
    dl = st.columns([1, 1, 2])
    dl[0].download_button("⬇ Translation (TXT)",
                          "\n\n".join(f"=== Page {p} ===\n{t['text']}" for p, t in tr_pages.items()),
                          file_name=f"{stem}_{target}.txt", mime="text/plain")
    with_tr = [dict(r, translation=tr_pages.get(r["page"])) for r in results]
    dl[1].download_button("⬇ Full results (JSON)",
                          json.dumps(P.to_json_ready(with_tr), ensure_ascii=False, indent=2),
                          file_name=f"{stem}_results_{target}.json", mime="application/json",
                          help="Everything the pipeline found, with the translation added to each page.")

# ----------------------------------------------------------------- page by page
st.divider()
st.subheader("📄 Page by page")


def show_page(r):
    """Everything about one page: picture, how it was sorted and read, final text, translation, tables, teaching."""
    left, right = st.columns([1, 1.3])
    with left:
        st.image(render(data, name, r["page"]), caption="Original page", width="stretch")
        if r["ocr"] and r["ocr"].get("_cleaned_png"):
            with st.expander("What the OCR saw (after OpenCV clean-up)"):
                st.image(r["ocr"]["_cleaned_png"], width="stretch")
    with right:
        st.markdown(f"### {TYPE_ICON.get(r['type'], '')} Sorted as **{r['type']}**")
        st.markdown(f"**Why:** {r['reason']}")
        sg = r["signals"]
        st.caption(f"Signals → chars: {sg['chars']} · image cover: {sg['image_cover']:.0%} · table grids: "
                   f"{sg['tables']} · garbled words: {sg['garbled_share']:.0%}")
        st.markdown("**Route:** " + (" → ".join(r["route"]) or "nothing to extract"))
        for flag in r["flags"]:
            st.warning(flag)
        if r["ocr"]:
            o = r["ocr"]
            c = st.columns(2) + st.columns(2)
            c[0].metric("OCR confidence", f"{o['confidence']:.0f}%")
            c[1].metric("Read as", o["ocr_language"])
            c[2].metric("Tilt fixed", f"{o['tilt_fixed_deg']:+.1f}°")
            c[3].metric("Turned upright", f"{o['turned_deg']}°")
            st.caption("Time: " + " · ".join(f"{k} {v} s" for k, v in o["timings"].items()))

        st.markdown("#### ✅ Final text")
        if r["segments"]:
            counts = pd.Series([sgm["source"] for sgm in r["segments"]]).value_counts()
            st.caption("Lines from: " + " · ".join(f"{src} {n}" for src, n in counts.items()))
            st.code(r["final_text"], language=None, wrap_lines=True, height=min(420, 60 + 22 * len(r["segments"])))
            with st.expander("Line by line: where each line came from + confidence"):
                st.dataframe(pd.DataFrame([{"Source": sgm["source"], "Confidence": f"{sgm['conf']:.0f}%",
                                            "Text": sgm["text"]} for sgm in r["segments"]]),
                             hide_index=True, width="stretch")
        else:
            st.caption("No text on this page.")

        tr_page = tr_pages.get(r["page"]) if tr_pages else None
        if tr_page:
            st.markdown(f"#### 🌐 Translation into {T.name(tr_page['to'])}")
            if tr_page["text"].strip():
                st.code(tr_page["text"], language=None, wrap_lines=True,
                        height=min(420, 60 + 22 * max(1, len(tr_page["parts"]))))
            else:
                st.caption("Nothing to translate on this page.")
            for fl in tr_page["flags"]:
                st.warning(fl)
            with st.expander("Side by side: each part, original → translation"):
                st.dataframe(pd.DataFrame([{"Original": p_["text"], T.name(tr_page["to"]): p_["translation"],
                                            "How": p_["how"] + (" ⚠️" if p_.get("flag") else "")}
                                           for p_ in tr_page["parts"]]), hide_index=True, width="stretch")

        for i, t in enumerate(r["tables"], 1):
            st.markdown(f"#### 📊 Table {i}")
            rows_ = t["rows"]
            df = (pd.DataFrame(rows_[1:], columns=[c_ or f"col{j}" for j, c_ in enumerate(rows_[0])])
                  if len(rows_) > 1 else pd.DataFrame(rows_))
            st.dataframe(df, hide_index=True, width="stretch")

        with st.expander("✏️ Teach the system (correct this page)"):
            if learner.readonly:
                st.caption("Switched off for visitors (online demo and shared link), so one visitor can't change "
                           "results for everyone else. It works in the owner's own copy.")
            with st.form(f"teach_{run_id}_{r['page']}"):
                new_type = st.selectbox("Correct page type", TYPES, index=TYPES.index(r["type"]))
                new_text = st.text_area("Correct text (fix any wrong words)", r["final_text"], height=220)
                if st.form_submit_button("Save correction", type="primary", disabled=learner.readonly):
                    for msg in learner.save_feedback(name, r, new_type, new_text):
                        st.success(msg)
                    st.caption("Run the pipeline again to see it applied.")


def page_label(r):
    return f"{TYPE_ICON.get(r['type'], '')} Page {r['page']}" + (" ⚠️" if r["flags"] and r["type"] != "blank" else "")


if len(results) <= 8:  # a short document: one tab per page
    for tab, r in zip(st.tabs([page_label(r) for r in results]), results):
        with tab:
            show_page(r)
else:  # a long document: show one page at a time (50 tabs would make the screen slow to draw and to use)
    review = [i for i, r in enumerate(results) if r["flags"] and r["type"] != "blank"]
    c = st.columns([2, 3])
    only_review = c[1].toggle(f"Only pages that need a check ({len(review)})", value=False, disabled=not review,
                              key=f"only_review_{run_id}")
    shown = review if only_review and review else list(range(len(results)))
    i = c[0].selectbox("Show page", shown, format_func=lambda i: page_label(results[i]) + f" · {results[i]['type']}",
                       key=f"page_pick_{run_id}_{only_review}")
    show_page(results[i])
