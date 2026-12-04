"""
app.py - the demo screen: try the pipeline on any document and see what it does, page by page.

Start it from the project folder:   streamlit run src/app.py     (opens http://localhost:8501)
"""

import csv
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ai  # noqa: E402
import pipeline as P  # noqa: E402
import summary as S  # noqa: E402
from learning import PUBLIC, Learner  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MAX_PAGES = int(os.environ.get("MAX_PAGES", "10" if PUBLIC else "0"))  # 0 = no limit
SAMPLES = ROOT / "samples"
TYPES = ["text", "table", "scanned", "mixed", "image", "blank"]
TYPE_ICON = {"text": "📝", "table": "📊", "scanned": "🖨️", "mixed": "🧩", "blank": "⬜", "image": "🖼️"}
LANG_NAME = {"en": "English", "hi": "Hindi", "ta": "Tamil", "zh": "Chinese", "fr": "French", "es": "Spanish",
             "de": "German", "-": "-"}
MODES = {"Auto": "Auto ladder (recommended)", "Tesseract": "Tesseract only (fastest)",
         "PaddleOCR": "PaddleOCR only (AI)"}

st.set_page_config(page_title="Document AI - demo", page_icon="📄", layout="wide")


@st.cache_resource
def get_learner():
    return Learner()


@st.cache_data
def answer_key():
    key, notes, pages = {}, {}, {}
    with open(SAMPLES / "labels.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key[(r["file"], int(r["page"]))] = r["page_type"]
            notes.setdefault(r["file"], r["notes"])
            pages[r["file"]] = pages.get(r["file"], 0) + 1
    return key, notes, pages


@st.cache_data
def render(data: bytes, name: str, number: int, dpi=110):
    return P.open_document(data, name)[number - 1].get_pixmap(dpi=dpi).tobytes("png")


def lang_label(codes):
    return ", ".join(LANG_NAME.get(c, c) for c in codes) or "-"


learner = get_learner()
key, notes, page_counts = answer_key()
ai_ok = ai.available()

# ----------------------------------------------------------------- header + the chain
st.title("📄 Document AI pipeline - live demo")
steps = [("1 Intake", True), ("2 Sort pages", True), ("3 Extract + OCR ladder", True), ("4 Confidence", True),
         ("5 Language", True), ("6 Translate", False), ("7 Rebuild layout", False), ("8 Output", True),
         ("+ Learning", True), ("+ Summary", True)]
st.markdown(" → ".join(f"**{s}** ✅" if done else f"<span style='color:gray'>{s} (later)</span>"
                       for s, done in steps), unsafe_allow_html=True)
if PUBLIC:
    st.info(f"🌐 **Online demo.** Files you upload are read on a server (Streamlit Community Cloud, USA) and are "
            f"**not kept** after processing. Please don't upload confidential or personal documents. "
            f"Up to {MAX_PAGES} pages and 25 MB per file. The first scanned page can take up to a minute "
            f"while the AI reader loads.")

# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("1. Pick a document")
    source = st.radio("Source", ["Test samples", "Upload my own"], horizontal=True, label_visibility="collapsed")
    if source == "Test samples":
        files = sorted(p.name for p in SAMPLES.glob("sample_*"))
        name = st.selectbox("Sample", files, format_func=lambda f: f"{f}  ({page_counts.get(f, 1)} p)")
        st.caption(notes.get(name, ""))
        data = (SAMPLES / name).read_bytes()
    else:
        up = st.file_uploader("PDF or image", type=["pdf", "png", "jpg", "jpeg", "tif", "tiff"])
        if not up:
            st.info("Upload a PDF, a scan or a phone photo of a document.")
            st.stop()
        name, data = up.name, up.getvalue()

    st.header("2. Settings")
    mode = st.radio("OCR for scanned pages", list(MODES), format_func=MODES.get,
                    help="Auto: Tesseract first (fast); if unsure, PaddleOCR re-reads the page; lines still unsure "
                         "go to the TrOCR handwriting model. The router learns which pages to send straight to PaddleOCR.")
    ocr_lang = st.selectbox("OCR language", ["auto", "eng", "hin", "tam", "chi_sim"],
                            format_func=lambda c: {"auto": "Auto-detect", **P.LANG_NAMES}.get(c, c))
    use_claude = st.checkbox("Ask Claude AI to read pages that are still unsure", value=False, disabled=not ai_ok,
                             help="Optional and paid: sends the page picture to Anthropic's API.")
    if not ai_ok:
        st.caption("Claude features are off: no API key on this computer (optional - see README).")
    run = st.button("▶ Run pipeline", type="primary", width="stretch")

    st.header("🧠 What it has learned")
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
    if PUBLIC:
        st.caption("Learning is read-only in the online demo: visitors' files and corrections are never saved.")
    if s["avg_seconds_ocr_page"]:
        st.caption(f"**Average time per OCR page so far:** {s['avg_seconds_ocr_page']:.1f} s")
    if learner.fixes:
        with st.expander("Learned word fixes"):
            for wrong, fix in list(learner.fixes.items()):
                cc = st.columns([3, 1])
                cc[0].write(f"`{wrong}` → `{fix['to']}` ({fix['times']}x)")
                if cc[1].button("forget", key=f"forget_{wrong}"):
                    learner.forget_fix(wrong)
                    st.rerun()

# ----------------------------------------------------------------- run (with cache)
settings = {"mode": mode, "lang": ocr_lang, "claude": use_claude}
store = st.session_state.setdefault("runs", {})
run_key = f"{name}|{len(data)}|{mode}|{ocr_lang}|{use_claude}"
if run:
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
        bar = st.progress(0.0, text="Starting...")
        results = []
        for i, page in enumerate(pages, 1):
            bar.progress((i - 1) / len(pages), text=f"Page {i} of {len(pages)}: sorting, extracting, reading...")
            results.append(P.process_page(page, i, mode, ocr_lang, use_claude, learner=learner))
        bar.empty()
        learner.cache_put(ckey, results)
        learner.log(name, results, settings)
    st.session_state["run_id"] = st.session_state.get("run_id", 0) + 1
    store[run_key] = {"results": results, "cached": from_cache, "wall": time.time() - t0, "note": note}
    st.session_state.pop("summary", None)
    st.session_state.pop("ai_summary", None)

entry = store.get(run_key)
st.subheader(name)
if not entry:
    cols = st.columns([1, 2])
    cols[0].image(render(data, name, 1), caption="Page 1 preview", width="stretch")
    cols[1].info("Press **▶ Run pipeline** in the sidebar to process this document.")
    st.stop()
results = entry["results"]
run_id = st.session_state.get("run_id", 0)

# ----------------------------------------------------------------- overview
if entry.get("note"):
    st.warning(entry["note"])
if entry["cached"]:
    st.success(f"⚡ Loaded in {entry['wall']:.2f} s - this exact file was processed before with the same settings "
               f"(first run took {sum(r['seconds'] for r in results):.1f} s).")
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
m = st.columns(4)
m[0].metric("Pages", len(results))
if is_sample:
    m[1].metric("Sorted correctly", f"{sum(x['Correct'] == '✅' for x in rows)}/{len(results)}")
m[2].metric("Need review", sum(bool(r["flags"]) and r["type"] != "blank" for r in results))
m[3].metric("Processing time", f"{sum(r['seconds'] for r in results):.1f} s")
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
st.download_button("⬇ Download results (JSON)", json.dumps(P.to_json_ready(results), ensure_ascii=False, indent=2),
                   file_name=Path(name).stem + "_results.json", mime="application/json")

# ----------------------------------------------------------------- optional summary
st.divider()
st.subheader("📝 Summary (optional)")
b = st.columns([1, 1, 2])
if b[0].button("Quick summary (free, on this computer)", width="stretch"):
    st.session_state["summary"] = S.summarize(results, name)
if b[1].button("AI summary (Claude, paid)", width="stretch", disabled=not ai_ok,
               help=None if ai_ok else "Needs an Anthropic API key - see README"):
    with st.spinner("Asking Claude..."):
        st.session_state["ai_summary"] = ai.summarize(S.for_ai(results))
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
        st.markdown("**Claude's summary:**\n\n" + text)

# ----------------------------------------------------------------- page by page
st.divider()
st.subheader("Page by page")
tabs = st.tabs([f"{TYPE_ICON.get(r['type'], '')} Page {r['page']}" for r in results])
for tab, r in zip(tabs, results):
    with tab:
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

            for i, t in enumerate(r["tables"], 1):
                st.markdown(f"#### 📊 Table {i}")
                rows_ = t["rows"]
                df = (pd.DataFrame(rows_[1:], columns=[c_ or f"col{j}" for j, c_ in enumerate(rows_[0])])
                      if len(rows_) > 1 else pd.DataFrame(rows_))
                st.dataframe(df, hide_index=True, width="stretch")

            with st.expander("✏️ Teach the system (correct this page)"):
                if PUBLIC:
                    st.caption("Switched off in the online demo, so one visitor can't change results for everyone "
                               "else. It works in the version that runs on your own laptop.")
                with st.form(f"teach_{run_id}_{r['page']}"):
                    new_type = st.selectbox("Correct page type", TYPES, index=TYPES.index(r["type"]))
                    new_text = st.text_area("Correct text (fix any wrong words)", r["final_text"], height=220)
                    if st.form_submit_button("Save correction", type="primary", disabled=PUBLIC):
                        for msg in learner.save_feedback(name, r, new_type, new_text):
                            st.success(msg)
                        st.caption("Run the pipeline again to see it applied.")
