"""
app.py - the demo screen: try the pipeline on any document and see what it does, page by page.

Start it from the project folder:   streamlit run src/app.py     (opens http://localhost:8501)
"""

import base64
import csv
import hashlib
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
# a new app.py could run with an old learning.py (ImportError) or an old fields.py (old results). If any of our files
# changed since it was imported: import them all again, and empty the caches (models and results made by the old code).
# "All" is every .py file in src/, listed when the app runs, so a file added later is covered too (but not app.py:
# Streamlit runs it as the main script, it is not imported).
OWN = sorted(p.stem for p in SRC.glob("*.py") if p.stem != "app")
CODE_STAMP = tuple((name, (SRC / f"{name}.py").stat().st_mtime) for name in OWN)
if "pipeline" in sys.modules and getattr(sys.modules["pipeline"], "CODE_STAMP", None) != CODE_STAMP:
    for name in OWN:
        sys.modules.pop(name, None)
    st.cache_data.clear()
    st.cache_resource.clear()
sys.path.insert(0, str(SRC))
import compare as CMP  # noqa: E402
import dashboard as DB  # noqa: E402
import export as EX  # noqa: E402
import heatmap as HM  # noqa: E402
import local_ai as LAI  # noqa: E402
import mask as M  # noqa: E402
import pipeline as P  # noqa: E402
import pictures as PIC  # noqa: E402
import rebuild as RB  # noqa: E402
import summary as S  # noqa: E402
import translate as T  # noqa: E402
import fields as FL  # noqa: E402
from learning import DATA, PUBLIC, SHARED, Learner, read_jsonl  # noqa: E402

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
TYPE_ICON = {"text": "📝", "table": "📊", "scanned": "🖨️", "mixed": "🧩", "blank": "⬜", "image": "🖼️", "error": "❌"}
MODES = {"Auto": "Auto ladder (recommended)", "Tesseract": "Tesseract only (fastest)",
         "PaddleOCR": "PaddleOCR only (AI)"}
STEPS = [("Intake", True), ("Sort pages", True), ("Extract + OCR ladder", True), ("Confidence", True),
         ("Language", True), ("Translate", "local AI"), ("Rebuild layout", True), ("Output", True),
         ("Learning", True), ("Summary", True), ("Main fields", True), ("Compare", True), ("Dashboard", True)]

st.set_page_config(page_title="Document AI Pipeline", page_icon="📄", layout="wide")

# The look: Streamlit's own parts, coloured by the theme in .streamlit/config.toml (light and dark). Only the header
# band below is drawn by hand, with see-through colours so it suits both light and dark mode.
LOGO = ('<img alt="" width="26" height="26" src="data:image/svg+xml;base64,' + base64.b64encode(
    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="1.8" '
    b'stroke-linecap="round" stroke-linejoin="round"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 '
    b'2-2V8z"/><path d="M14 3v5h5"/><path d="M9 13h6"/><path d="M9 17h4"/></svg>').decode() + '">')  # a document icon


def header_band(subtitle):
    st.html(f"""
<div style="display:flex;align-items:center;gap:16px;padding:18px 22px;border-radius:16px;margin-bottom:4px;
            background:linear-gradient(110deg,rgba(37,99,235,.13),rgba(124,58,237,.10) 55%,rgba(16,185,129,.08));
            border:1px solid rgba(37,99,235,.20)">
  <div style="flex:none;width:48px;height:48px;border-radius:14px;display:flex;align-items:center;justify-content:center;
              background:linear-gradient(135deg,#2563EB,#7C3AED);box-shadow:0 10px 24px -10px rgba(37,99,235,.8)">{LOGO}</div>
  <div style="min-width:0">
    <div style="font-size:1.6rem;font-weight:700;letter-spacing:-.02em;line-height:1.2">Document AI Pipeline</div>
    <div style="font-size:.95rem;opacity:.72;margin-top:3px">{subtitle}</div>
  </div>
</div>""")


def badge(text, color="gray"):
    """A small coloured label (Streamlit markdown). Square brackets would end it early, so they become round ones."""
    return f":{color}-badge[{str(text).replace('[', '(').replace(']', ')')}]"


SHARE_CODE = os.environ.get("SHARE_CODE", "")
if SHARED and SHARE_CODE and not st.session_state.get("code_ok"):  # shared link: only people with the code get in
    header_band("Shared from the owner's computer. Type the access code to come in.")
    gate = st.columns([1, 1.2, 1])[1]
    with gate.container(border=True):
        code = st.text_input("Access code", type="password", help="The person who sent you the link has it.")
        if hmac.compare_digest(code.strip().encode(), SHARE_CODE.encode()):  # as bytes: any typed letter (é, 😀) works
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
                note = notes.setdefault(r["file"], [])
                if (r.get("notes") or BUNDLE_NOTE) not in note:  # one line per different note (pages often share one)
                    note.append(r.get("notes") or BUNDLE_NOTE)
                pages[r["file"]] = pages.get(r["file"], 0) + 1
    return key, {f: " ".join(n) for f, n in notes.items()}, pages


@st.cache_data(max_entries=200)  # page pictures for the screen; capped so many big uploads can't fill the memory
def render(data: bytes, name: str, number: int, dpi=110):
    return P.open_document(data, name)[number - 1].get_pixmap(dpi=dpi).tobytes("png")


def marked(picture, boxes, scale):
    """A page picture (PNG bytes or a PIL image) with numbered boxes: a translated part and the original it
    replaces carry the same number. boxes: [(number, [x0, y0, x1, y1])]; scale: picture pixels per box unit."""
    import io

    from PIL import Image, ImageDraw
    img = (picture if isinstance(picture, Image.Image) else Image.open(io.BytesIO(picture))).convert("RGBA")
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(over)
    for k, b in boxes:
        x0, y0, x1, y1 = (v * scale for v in b)
        draw.rectangle([x0, y0, x1, y1], fill=(255, 196, 0, 55), outline=(214, 120, 0, 255), width=2)
        draw.rectangle([x0, y0 - 11, x0 + 7 * len(str(k)) + 4, y0], fill=(214, 120, 0, 255))
        draw.text((x0 + 2, y0 - 11), str(k), fill=(255, 255, 255, 255))
    return Image.alpha_composite(img, over).convert("RGB")


@st.cache_data(max_entries=20)
def page_count(data: bytes, name: str):
    """Opens the file once to check it can be read (raises P.DocumentError with the reason if not)."""
    return P.open_document(data, name).page_count


def show_rebuilt(tr_pages, target, stem):
    """Step 7: the translated document in its original layout, a download, and each page next to the original."""
    st.markdown("##### 📄 The translated document, in the original layout")
    sig = hashlib.sha256(json.dumps({p: t["text"] for p, t in tr_pages.items()}, ensure_ascii=False).encode()).hexdigest()
    built = entry.setdefault("rebuilt", {}).get(target)
    if built and built["sig"] != sig:   # a translation was corrected since: make it again
        built = None
    if not built:
        st.caption("The translation is written into the pages, in place of the original text: same positions, sizes "
                   "and colours; pictures, table lines and numbers stay as they are. On scanned pages and photos "
                   "each line is painted over with the paper's own shade and the translation written in its place "
                   "(the page becomes the straightened picture).")
        if st.button("📄 Make the translated PDF", type="primary"):
            with st.spinner("Writing the translation into the pages (table rows and forms line by line)..."):
                pdf, report = RB.rebuild(data, name, results, tr_pages, get_translator(), target)
            built = entry["rebuilt"][target] = {"sig": sig, "pdf": pdf, "report": report}
    if not built:
        return
    rep, out_name = built["report"], f"{stem}_{target}.pdf"
    if rep["parts_written"]:
        st.success(f"{rep['parts_written']} part(s) written into {rep['pages_rebuilt']} page(s).")
    else:
        st.warning("Nothing could be written into the pages, so this PDF is the same as the original. "
                   "The reasons are listed below.")
    left = rep["kept_pages"] + rep["skipped"] + rep["notes"]
    if left:
        with st.expander(f"Left as they were, or worth a look ({len(left)})", expanded=not rep["parts_written"]):
            st.markdown("\n".join(f"- {x}" for x in left))
    st.download_button("⬇ Translated PDF (same layout)", built["pdf"], file_name=out_name, mime="application/pdf")
    n = len(results)
    number = st.selectbox("Page", range(1, n + 1), key=f"rebuilt_page_{target}") if n > 1 else 1
    places = rep.get("places", {}).get(number) or rep.get("places", {}).get(str(number)) or []
    light = st.toggle("🔦 Highlight matching parts", value=bool(places), disabled=not places,
                      key=f"rebuilt_light_{target}",
                      help="Each translated part and the original it replaces carry the same number.")
    left, right = render(data, name, number), render(built["pdf"], out_name, number)
    left_caption, zoom = f"Original, page {number}", 110 / 72   # render() draws at 110 dpi: points -> pixels
    if light and places:
        r = results[number - 1]
        picture = (r.get("ocr") or {}).get("_gray_jpg")
        if any("px" in pl for pl in places) and picture:   # a scan: its boxes are on the straightened picture
            import io

            from PIL import Image
            pic = Image.open(io.BytesIO(picture))
            fit_ = 900 / pic.width
            pic = pic.convert("RGB").resize((900, round(pic.height * fit_)))
            left = marked(pic, [(k, pl["px"]) for k, pl in enumerate(places, 1) if "px" in pl], fit_)
            left_caption += " (straightened, as the OCR read it)"
        else:
            left = marked(left, [(k, pl["original"]) for k, pl in enumerate(places, 1) if pl.get("original")], zoom)
        right = marked(right, [(k, pl["translated"]) for k, pl in enumerate(places, 1)], zoom)
    c = st.columns(2)
    c[0].image(left, caption=left_caption, width="stretch")
    c[1].image(right, caption=f"{T.name(target)}, page {number}", width="stretch")


def show_masked():
    """A copy of the document with the personal data hidden: removed from the PDF (not just covered), and the text."""
    built = entry.get("masked")
    if not built and st.button("🔒 Make a masked copy", help="Hides Aadhaar, PAN, phone numbers, bank details and "
                               "e-mail addresses. On pages with real text the values are deleted from the PDF, so they "
                               "can't be copied out; scanned pages become the cleaned-up scan with black boxes."):
        with st.spinner("Hiding personal data..."):
            pdf, report = M.mask_pdf(data, name, results)
        text = "\n\n".join(f"=== Page {r['page']} ===\n{M.mask_text(r['final_text'])[0]}" for r in results)
        built = entry["masked"] = {"pdf": pdf, "report": report, "text": text}
    if not built:
        return
    rep, stem = built["report"], Path(name).stem
    st.success(f"Hidden: {len(rep['hidden'])} value(s): " + ", ".join(
        f"{f['kind']} {M.hidden(f['value'])}" for f in rep["hidden"]))
    if rep["not_found"]:
        st.error("Not hidden in the PDF (its place on the page was not found) - check by hand: " + ", ".join(
            f"page {f['page']} {f['kind']}" for f in rep["not_found"]))
    if rep["scans_replaced"]:
        st.caption(f"Scanned page(s) {', '.join(map(str, rep['scans_replaced']))}: replaced by the cleaned-up scan "
                   "with the values blacked out.")
    c = st.columns([1, 1, 2])
    c[0].download_button("⬇ Masked PDF", built["pdf"], file_name=f"{stem}_masked.pdf", mime="application/pdf")
    c[1].download_button("⬇ Masked text (TXT)", built["text"], file_name=f"{stem}_masked.txt", mime="text/plain")


def show_picture(number, caption):
    try:
        st.image(render(data, name, number), caption=caption, width="stretch")
    except Exception as e:  # noqa: BLE001  a page that can't be drawn must not stop the screen
        st.caption(f"Page {number} can't be shown as a picture ({type(e).__name__}).")


def show_heatmap(r):
    """The page with each piece of text coloured by how sure the reading is (heatmap.py), made once per page."""
    maps = entry.setdefault("heatmaps", {})
    if r["page"] not in maps:
        try:
            maps[r["page"]] = HM.confidence_map(r, P.open_document(data, name)[r["page"] - 1])
        except Exception as e:  # noqa: BLE001  a page that can't be drawn must not stop the screen
            maps[r["page"]] = (None, {}, 0)
            st.caption(f"The heatmap of page {r['page']} can't be drawn ({type(e).__name__}).")
    png, counts, unplaced = maps[r["page"]]
    if not png:
        st.caption("No text with a position on this page" + (f" ({unplaced} line(s) read by the local AI, which "
                                                             "gives no positions)." if unplaced else "."))
        return
    st.image(png, width="stretch")
    dots = {"pdf": "🟦", "sure": "🟩", "fair": "🟧", "unsure": "🟥"}
    st.caption(" · ".join(f"{dots[b]} {n} {HM.LABELS[b]}" for b, n in counts.items() if n)
               + (f" · {unplaced} line(s) without a position (read by the local AI)" if unplaced else ""))
    weak = HM.unsure_lines(r)
    if weak:
        st.caption("Least sure: " + " · ".join(f"“{short(t, 30)}” ({c:.0f}%)" for t, c in weak[:5]))


def bars(title, counts, horizontal=False):
    """One single-series bar chart (one colour, no legend: the title names it), bars in the given order."""
    st.markdown(f"**{title}**")
    if not any(counts.values()):
        st.caption("Nothing yet.")
        return
    df = pd.DataFrame({"Group": list(counts), "Pages": list(counts.values())})
    st.bar_chart(df, x="Group", y="Pages", horizontal=horizontal, sort=False, height=220,
                 x_label="Pages" if horizontal else "", y_label="" if horizontal else "Pages")


def show_dashboard():
    """Numbers about everything processed so far (dashboard.py), and one row of main fields per document of this
    session. File names are shown only in the owner's own copy: the log may hold their private documents."""
    o = DB.overview(read_jsonl(DATA / "history.jsonl"))
    t = o["totals"]
    if t["pages"]:
        m = st.columns(5)
        m[0].metric("Documents", t["documents"], help="A document run more than once counts once (its latest run).")
        m[1].metric("Pages", t["pages"])
        m[2].metric("Read with OCR", t["ocr_pages"])
        m[3].metric("To check", t["to_check"], help=f"OCR pages below {P.REVIEW_BELOW}% sure.")
        m[4].metric("Seconds per OCR page", t["avg_seconds_ocr_page"] if t["avg_seconds_ocr_page"] else "-")
        m = st.columns(5)
        m[0].metric("Seconds per digital page", t["avg_seconds_digital_page"] or "-",
                    help="Text and table pages read straight from the PDF.")
        m[1].metric("Cost per page", f"₹{t['cost_per_page']:.0f}",
                    help="Every tool and model runs on this computer: no paid service is called, so no fees. "
                         "(The computer's own electricity is not counted.)")
        m[2].metric("Words read", f"{t['words']:,}" if t["pages_with_words"] else "-",
                    help=f"On {t['pages_with_words']} page(s): word counts are logged for pages read from 10 Dec 2026.")
        wpm = m[3].number_input("Your typing speed (words a minute)", min_value=1, max_value=300, value=None, step=5,
                                placeholder="enter it", key="dash_wpm",
                                help="Time yourself typing for a minute. The project sets no speed of its own.")
        minutes = DB.typing_minutes(t["words"], wpm) if t["pages_with_words"] else None
        m[4].metric("Typing time saved", "-" if minutes is None else
                    (f"{minutes / 60:.1f} h" if minutes >= 90 else f"{minutes:.0f} min"),
                    help="The words read ÷ your typing speed: the time it would take to type them by hand.")
        c = st.columns(2, gap="large")
        with c[0]:
            bars("Pages by type", o["by_type"], horizontal=True)
        with c[1]:
            bars("Pages by the tool that read them", o["by_tool"], horizontal=True)
        c = st.columns(2, gap="large")
        with c[0]:
            bars("OCR pages by how sure the reading was", o["by_band"], horizontal=True)
        with c[1]:
            bars("Pages per day", o["by_day"])
        if not (PUBLIC or SHARED):
            with st.expander(f"Documents processed ({t['documents']})"):
                st.dataframe(pd.DataFrame(o["documents"]), hide_index=True, width="stretch")
    else:
        st.caption("Nothing processed yet" + (": visitors' files are not kept, so this stays empty." if learner.readonly
                                              else "."))
    runs = st.session_state.get("runs", {})
    if runs:
        st.markdown(f"**This session's documents: main fields, one row each** ({len(runs)})")
        table = []
        for key, e in runs.items():
            if "fields_row" not in e:
                fname = e.get("name") or key.split("|")[1]
                sm = S.summarize(e["results"], fname)
                e["fields_row"] = {"File": fname, "Type": sm["doc_type"], **FL.as_row(sm["fields"])}
            table.append(e["fields_row"])
        cols = list(dict.fromkeys(k for r in table for k in r if k != "Needs a look")) + ["Needs a look"]
        df = pd.DataFrame(table, columns=cols).fillna("")
        st.dataframe(df, hide_index=True, width="stretch")
        st.download_button("⬇ These rows (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                           file_name="documents_fields.csv", mime="text/csv",
                           help="Opens in Excel. For a whole folder at once: python src/batch.py FOLDER (fields.csv).")


def show_compare(results, name):
    """This document next to another one read in this session: main fields, GSTINs, and lines only in one."""
    runs = st.session_state.get("runs", {})
    others = [k for k in runs if k != run_key]
    if not others:
        st.info("Read a second document (choose it in the sidebar and press ▶ Run), then come back here: any two "
                "documents read in this session can be compared, e.g. two versions of one invoice, or a lorry "
                "receipt and the invoice for the same goods.")
        return
    k2 = st.selectbox("Compare with", others[::-1], key=f"cmp_pick_{run_id}",
                      format_func=lambda k: f"{runs[k].get('name', k)}  ({runs[k].get('mode', '')})")
    cache = entry.setdefault("compare", {})
    if k2 not in cache:
        other = runs[k2]
        sum_a = S.summarize(results, name)
        sum_b = S.summarize(other["results"], other.get("name", ""))
        cache[k2] = CMP.compare(sum_a, results, sum_b, other["results"])
    c = cache[k2]
    a, b = name, runs[k2].get("name", "the other document")
    if a == b:
        a, b = f"{a} (this run)", f"{b} (other run)"
    m = st.columns(3)
    m[0].metric("Texts alike", f"{c['similarity']:.0f}%", help="Word by word, ignoring capitals and line breaks.")
    m[1].metric("Fields that agree", sum(f["same"] is True for f in c["fields"]))
    m[2].metric("Fields that differ", sum(f["same"] is False for f in c["fields"]))
    st.caption(f"**{a}**: {c['types'][0]} · **{b}**: {c['types'][1]}")
    if c["fields"]:
        st.dataframe(pd.DataFrame([{"Field": f["field"], a: f["a"] or "", b: f["b"] or "",
                                    "": {True: "✓ same", False: "≠ differs", None: "only in one"}[f["same"]]}
                                   for f in c["fields"]]), hide_index=True, width="stretch")
    p = c["parties"]
    if p["both"] or p["only_a"] or p["only_b"]:
        st.caption("**GSTINs in both** (the same business): " + (", ".join(p["both"]) or "none")
                   + (f" · only in {a}: {', '.join(p['only_a'])}" if p["only_a"] else "")
                   + (f" · only in {b}: {', '.join(p['only_b'])}" if p["only_b"] else ""))
    with st.expander(f"Lines only in one of them ({len(c['only_a'])} / {len(c['only_b'])})"):
        lc = st.columns(2)
        lc[0].markdown(f"**Only in {a}**")
        lc[0].code("\n".join(c["only_a"]) or "-", language=None, wrap_lines=True)
        lc[1].markdown(f"**Only in {b}**")
        lc[1].code("\n".join(c["only_b"]) or "-", language=None, wrap_lines=True)


def lang_label(codes):
    return ", ".join(T.name(c) for c in codes if c != "-") or "-"


def sure_badge(r):
    """How sure the reading of a page is, as a coloured label (the pipeline's own thresholds decide the colour)."""
    if r["type"] == "error":
        return badge("could not be read", "red")
    if r["type"] == "blank":
        return badge("blank", "gray")
    if not r["ocr"]:
        return badge("exact text from the PDF", "green")
    c = r["ocr"]["confidence"]
    return badge(f"OCR {c:.0f}% sure", "green" if c >= P.TESSERACT_GOOD_ENOUGH else
                 "orange" if c >= P.REVIEW_BELOW else "red")


def needs_check(r):
    return bool(r["flags"]) and r["type"] != "blank"


def short(text, n=40):
    """On one line, at most n characters (for an entry in a list)."""
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n - 1] + "…"


learner = get_learner()
key, notes, page_counts = answer_key()
# The local AI model for summaries and re-reading hard pages (Qwen3-VL through Ollama, see local_ai.py)
if PUBLIC:
    ai_ok, ai_msg = False, "Local AI is switched off in this online demo (it needs a few GB of memory)."
    hindi_ok = False
else:
    ai_ok, ai_msg = LAI.status(LAI.ASSISTANT_MODEL)
    hindi_ok = LAI.status(LAI.HANDWRITING_MODEL)[0]   # the optional Hindi handwriting model

# ----------------------------------------------------------------- sidebar: document, settings, what it learned
with st.sidebar:
    st.subheader("📂 Document")
    up = st.file_uploader("Upload a PDF, a scan or a phone photo", type=["pdf", "png", "jpg", "jpeg", "tif", "tiff"])
    pick = st.selectbox("Or try a test sample", ["-"] + list(SAMPLE_FILES),
                        format_func=lambda f: "Choose a sample..." if f == "-" else f"{f}  ({page_counts.get(f, 1)} p)")
    if pick != "-":
        st.caption(notes.get(pick, "") + (" **Your upload is used:** remove it to use this sample." if up else ""))
    if up:
        name, data = up.name, up.getvalue()
    elif pick != "-":
        name, data = pick, SAMPLE_FILES[pick].read_bytes()
    else:
        name, data = None, b""
    # the file's fingerprint: two different files with the same name and size are never mixed up
    doc_id = hashlib.sha256(data).hexdigest()[:16] if name else ""
    try:  # opened once here, so a file that can't be used never offers a Run button
        n_pages, file_error = (page_count(data, name), None) if name else (0, None)
    except P.DocumentError as e:
        n_pages, file_error = 0, e

    with st.expander("⚙️ Reading settings"):
        mode = st.radio("OCR for scanned pages", list(MODES), format_func=MODES.get,
                        help="Auto: Tesseract first (fast); if unsure, PaddleOCR re-reads the page; lines still "
                             "unsure go to the TrOCR handwriting model. The router learns which pages to send "
                             "straight to PaddleOCR.")
        ocr_lang = st.selectbox("OCR language", ["auto", "eng", "hin", "tam", "chi_sim"],
                                format_func=lambda c: {"auto": "Auto-detect", **P.LANG_NAMES}.get(c, c),
                                help="Auto-detect picks one script per page. For a page that mixes Hindi and "
                                     "English, choose Hindi: its readers also read English.")
        ai_reread = st.checkbox("Let the local AI re-read pages that are still unsure", value=ai_ok, disabled=not ai_ok,
                                help="Free, on this computer: the Qwen3-VL model reads the page picture when the OCR "
                                     "readers are below 75% sure. It takes longer, so it is used only for those pages.")
        if not ai_ok:
            st.caption(ai_msg)
        if hindi_ok:
            st.caption(f"✍️ Unsure lines in Hindi are read again by a Hindi handwriting model. {LAI.HANDWRITING_CREDIT}.")
    st.caption(f"{MODES[mode].split(' (')[0]} · {'auto language' if ocr_lang == 'auto' else P.LANG_NAMES[ocr_lang]}"
               f" · AI re-read {'on' if ai_reread else 'off'}")
    run = st.button("▶ Run pipeline", type="primary", width="stretch", disabled=not name or file_error is not None)

    st.divider()
    st.subheader("🧠 What it has learned")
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
    tr_fixes = {} if PUBLIC else get_translator().corrections
    if tr_fixes:
        st.caption(f"**Translation corrections:** {len(tr_fixes)}, used again whenever the same text comes up")
    if learner.readonly:
        st.caption("Learning is read-only for visitors: their files and corrections are never saved.")
    if s["avg_seconds_ocr_page"]:
        st.caption(f"**Average time per OCR page so far:** {s['avg_seconds_ocr_page']:.1f} s")
    if learner.fixes and not SHARED:  # the owner's word fixes may come from their own documents
        with st.expander("Learned word fixes"):
            for wrong, fix in list(learner.fixes.items()):
                cc = st.columns([3, 1], vertical_alignment="center")
                cc[0].write(f"`{wrong}` → `{fix['to']}` ({fix.get('times', 1)}x)")
                if not learner.readonly and cc[1].button("forget", key=f"forget_{wrong}"):
                    learner.forget_fix(wrong)
                    st.rerun()
    if tr_fixes and not SHARED:  # the owner's own translations, which may come from their own documents
        with st.expander("Your translation corrections"):
            fixes_ = list(tr_fixes.items())
            i = st.selectbox("Correction", range(len(fixes_)), key="tr_fix_pick", format_func=lambda i: (
                f"{T.name(fixes_[i][0][0])} → {T.name(fixes_[i][0][1])}: “{short(fixes_[i][0][2])}” → "
                f"“{short(fixes_[i][1])}”"))
            if not learner.readonly and st.button("forget", key="tr_fix_forget", help=(
                    "From then on the AI's translation of this text is used again. Translate again to see it.")):
                src_, tgt_, text_ = fixes_[i][0]
                get_translator().forget(src_, tgt_, text_)
                for e in st.session_state.get("runs", {}).values():  # a translation on screen made with it is dropped
                    pages_ = e.get("translations", {}).get(tgt_) or {}
                    if any((p["from"], p["text"]) == (src_, text_) for t in pages_.values() for p in t["parts"]):
                        e["translations"].pop(tgt_)
                st.rerun()
    type_fixes = [] if PUBLIC or SHARED else learner.type_corrections()
    if type_fixes:  # the owner's own corrections of page types
        with st.expander("Your page-type corrections"):
            j = st.selectbox("Correction", range(len(type_fixes)), key="type_fix_pick", format_func=lambda j: (
                f"{type_fixes[j]['file']} p.{type_fixes[j]['page']}: {type_fixes[j]['predicted_type']} → "
                f"{type_fixes[j]['correct_type']}"))
            if not learner.readonly and st.button("forget", key="type_fix_forget", help=(
                    "The page sorter is trained again without this correction. Run the document again to see it.")):
                learner.forget_type(type_fixes[j]["file"], type_fixes[j]["page"])
                st.rerun()

# ----------------------------------------------------------------- header
header_band("Sorts every page, reads text, tables, scans and handwriting, checks its own work, summarises and "
            "translates. Free, and the AI runs on your own computer.")
st.markdown(" ".join(badge(f"✓ {s_}", "green") if done is True else badge(f"{s_} · {done}", "blue") if done
                     else badge(f"{s_} · later", "gray") for s_, done in STEPS)
            + "  " + (badge("🟢 local AI ready", "green") if ai_ok else badge("⚪ local AI off", "gray")))
if PUBLIC:
    st.info(f"🌐 **Online demo.** Files you upload are read on a server (Streamlit Community Cloud, USA) and are "
            f"**not kept** after processing. Please don't upload confidential or personal documents. "
            f"Up to {MAX_PAGES} pages and 25 MB per file. The first scanned page can take up to a minute "
            f"while the AI reader loads.")
if SHARED:
    st.info("🔗 **Shared from the owner's computer**, with every feature. Files you upload are read on that computer "
            "and **not kept**, and nothing you do changes the system. Please don't upload confidential or personal "
            "documents.")

# ----------------------------------------------------------------- nothing picked yet: how to start
if not name:
    st.write("")
    how = st.columns(3, gap="medium")
    for col, (n, title, text) in zip(how, [
            ("1", "Choose a document", "Upload a PDF, a scan or a phone photo in the sidebar, or pick one of the "
                                       "test samples there."),
            ("2", "Run the pipeline", "Every page is sorted and read with the right tool. Unsure pages are flagged "
                                      "for a person."),
            ("3", "Explore", "See each page next to its text, get a summary, translate it, and teach the system "
                             "where it went wrong.")]):
        with col.container(border=True):
            st.markdown(f"{badge(n, 'blue')} **{title}**")
            st.caption(text)
    st.write("")
    w = st.columns(3, gap="medium")
    w[0].markdown("**🗂️ Sort and read**  \nEvery page is sorted (text, table, scan, photo, blank) and read with the "
                  "right tool: exact text from digital PDFs, an OCR ladder for scans, photos and handwriting.")
    w[1].markdown("**✅ Check**  \nEvery result has a confidence score. Unsure pages are flagged for a person, and "
                  "the corrections people make are learned for next time.")
    w[2].markdown("**🌐 Summarise and translate**  \nA quick summary, an AI summary and translation into 7 languages, "
                  "with every number checked. The AI runs on your own computer.")
    st.write("")
    with st.expander("📊 Dashboard: everything processed so far"):
        show_dashboard()
    st.stop()


def run_from_main():
    st.session_state["run_now"] = True


if file_error:
    st.subheader(name)
    st.error(f"**This file can't be used.** {file_error}")
    st.stop()

# ----------------------------------------------------------------- run (with cache)
settings = {"mode": mode, "lang": ocr_lang, "ai_reread": ai_reread, "hindi": hindi_ok}
store = st.session_state.setdefault("runs", {})
run_key = f"{doc_id}|{name}|{mode}|{ocr_lang}|{ai_reread}"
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
    # a run keeps its own summaries and translations: they always belong to the results on screen, and a new run of
    # the same file (e.g. after teaching a word fix) starts without the old ones, which may no longer match its text
    store.pop(run_key, None)
    store[run_key] = {"results": results, "cached": from_cache, "wall": time.time() - t0, "note": note, "name": name,
                      "mode": mode,
                      "summary": None, "ai_summary": None, "translations": {}}
    while len(store) > 5:  # keep the last 5 runs: a long session with many big uploads must not fill the memory
        store.pop(next(iter(store)))


def run_time(results):
    """How long the whole document took (older saved results only have each page's own time)."""
    return results[0].get("run_seconds") or sum(r["seconds"] for r in results) if results else 0.0


entry = store.get(run_key)
if not entry:  # a document picked, not read yet
    with st.container(border=True):
        cols = st.columns([1, 2], gap="large", vertical_alignment="center")
        with cols[0]:
            show_picture(1, "Page 1")
        with cols[1]:
            st.markdown(f"### {name}")
            st.caption(f"{n_pages} page{'s' if n_pages != 1 else ''} · {len(data) / 1e6:.1f} MB"
                       + (f" · only the first {MAX_PAGES} pages are read here" if MAX_PAGES and n_pages > MAX_PAGES else ""))
            st.write("Ready to read. The settings are in the sidebar; the defaults suit most documents.")
            st.button("▶ Run pipeline", type="primary", on_click=run_from_main, key="run_main")
    st.stop()
results = entry["results"]
run_id = st.session_state.get("run_id", 0)

# ----------------------------------------------------------------- the document at a glance
# the answer key only applies to the test sample itself, not to another file that happens to have the same name
is_sample = (name, 1) in key and name in SAMPLE_FILES and (
    not up or hashlib.sha256(SAMPLE_FILES[name].read_bytes()).hexdigest()[:16] == doc_id)
st.markdown(f"### {name}")
if entry.get("note"):
    st.warning(entry["note"])
if entry["cached"]:
    st.caption(f"⚡ Loaded in {entry['wall']:.2f} s: this exact file was processed before with the same settings "
               f"(the first run took {run_time(results):.1f} s).")
rows = []
for r in results:
    expected = key.get((name, r["page"])) if is_sample else None
    rows.append({
        "Page": r["page"], "Sorted as": f"{TYPE_ICON.get(r['type'], '')} {r['type']}",
        **({"Answer key": expected, "Correct": "✅" if expected == r["type"] else "❌"} if is_sample else {}),
        "Sure (%)": None if r["type"] in ("blank", "error") else r["ocr"]["confidence"] if r["ocr"] else
                    (100.0 if r.get("segments") else None),
        "Language": lang_label(r["languages"]), "Tables": len(r["tables"]),
        "How it was read": (r["ocr"]["steps"][-1] if r["ocr"] and r["ocr"]["steps"] else
                            "exact text from the PDF" if r.get("segments") else ""),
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
m[3].metric("Need review", sum(needs_check(r) for r in results))
m[4].metric("Processing time", f"{run_time(results):.1f} s",
            help="From start to end. On a computer 4 pages are read at the same time, so the pages' own times "
                 "(in the overview) add up to more than this.")

# key + on_change: the open tab is remembered, so a button inside a tab (Translate, Quick summary...) doesn't send the
# screen back to the first tab when the app runs again
tab_overview, tab_pages, tab_summary, tab_translation, tab_compare, tab_dash = st.tabs(
    ["📋 Overview", "📄 Pages", "📝 Summary", "🌐 Translation", "🔀 Compare", "📊 Dashboard"],
    key="main_tabs", on_change="rerun")

with tab_compare:
    show_compare(results, name)
with tab_dash:
    show_dashboard()

# ----------------------------------------------------------------- overview: one row per page
with tab_overview:
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Sure (%)": st.column_config.ProgressColumn("Sure (%)", min_value=0, max_value=100, format="%.0f",
                                                    help="OCR confidence; 100 for exact text from the PDF"),
        "Page": st.column_config.NumberColumn("Page", width="small"),
        "Time (s)": st.column_config.NumberColumn("Time (s)", format="%.1f")})
    dl = st.columns(4)
    dl[0].download_button("⬇ Download results (JSON)",
                          json.dumps(P.results_file(results, name), ensure_ascii=False, indent=2),
                          file_name=Path(name).stem + "_results.json", mime="application/json", width="stretch",
                          help="Everything the pipeline found: page types, text with its source, tables, languages, "
                               "confidence and flags.")
    if "export" not in entry:  # made once per document (and again after a translation is added)
        entry["export"] = {}
    tr_all = entry.get("translations") or {}
    tr_last = tr_all[list(tr_all)[-1]] if tr_all else None
    ex_key = list(tr_all)[-1] if tr_all else ""
    if ex_key not in entry["export"]:
        ex_sum = S.summarize(results, name)
        try:
            xlsx = EX.to_excel(results, ex_sum, tr_last)
        except ImportError:  # openpyxl missing: everything else still works
            xlsx = None
        entry["export"] = {ex_key: (xlsx, EX.to_word(results, ex_sum, tr_last))}
    xlsx, docx = entry["export"][ex_key]
    dl[1].download_button("⬇ Excel (.xlsx)", xlsx or b"", file_name=Path(name).stem + ".xlsx", width="stretch",
                          disabled=xlsx is None,
                          mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                          help="Summary and main fields, every line of text, and each table on its own sheet "
                               "(numbers stored as numbers)" + (", and the translation." if tr_last else "."))
    dl[2].download_button("⬇ Word (.docx)", docx, file_name=Path(name).stem + ".docx", width="stretch",
                          mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                          help="Summary and main fields, then each page's text with its tables as Word tables"
                               + (", and the translation." if tr_last else "."))
    if "pictures" not in entry:
        try:
            entry["pictures"] = PIC.extract(P.open_document(data, name))
        except Exception:  # noqa: BLE001  a picture that can't be read must not stop the screen
            entry["pictures"] = []
    pics = entry["pictures"]
    dl[3].download_button(f"⬇ Pictures ({len(pics)})", PIC.as_zip(pics, Path(name).stem) if pics else b"",
                          file_name=Path(name).stem + "_pictures.zip", mime="application/zip", width="stretch",
                          disabled=not pics,
                          help="The logos, stamps and photos placed on the pages, as PNG files, with pictures.json "
                               "saying where each one sits (page, and box in points from the top-left)." if pics else
                               "No separate pictures in this file (a scan or photo is one picture: the page itself).")

# ----------------------------------------------------------------- summary (optional)
with tab_summary:
    b = st.columns([1, 1, 2])
    if b[0].button("⚡ Quick summary", width="stretch",
                   help="Instant and free: picks out the document type, key facts and key sentences."):
        entry["summary"] = S.summarize(results, name)
    if b[1].button("✨ AI summary", width="stretch", disabled=not ai_ok,
                   help="A written summary by the local AI (Qwen3-VL), free and on this computer. "
                        "Takes up to a minute." if ai_ok else ai_msg):
        with st.spinner("The local AI is reading the document..."):
            entry["ai_summary"] = LAI.summarize(S.for_ai(results))
    if not entry.get("summary") and not entry.get("ai_summary"):
        st.caption("Two kinds: a quick one (instant, rules and patterns) and a written one by the local AI.")
    if entry.get("summary"):
        sm = entry["summary"]
        with st.container(border=True):
            st.markdown(f"**Looks like:** {sm['doc_type']}" + (f" - *{sm['title']}*" if sm["title"] else ""))
            st.markdown("\n".join(f"- {x}" for x in sm["overview"]))
            if sm.get("fields"):
                st.markdown("**Main fields** (found from the labels printed on the document; ✓ = checked, "
                            "⚠ = a check failed, look at it):")
                table = pd.DataFrame([{"Field": f["field"], "Value": f["value"],
                                       "Check": {True: "✓", False: "⚠", None: ""}[f["check"]], "Note": f["note"]}
                                      for f in sm["fields"]])
                st.dataframe(table, hide_index=True, width="stretch")
                st.download_button("⬇ Main fields (CSV)", table.to_csv(index=False).encode("utf-8-sig"),
                                   file_name=f"{Path(name).stem}.fields.csv", mime="text/csv")
            if sm["facts"]:
                st.markdown("**Key facts found:**\n" + "\n".join(f"- {x}" for x in sm["facts"]))
            if sm["personal_data"]:
                st.warning("Contains personal data: " + ", ".join(sm["personal_data"]) + ". Values not shown here.")
                show_masked()
            if sm["key_sentences"]:
                st.markdown("**Key sentences:**\n" + "\n".join(f"> {x}\n" for x in sm["key_sentences"]))
    if entry.get("ai_summary"):
        text, err = entry["ai_summary"]
        if err:
            st.error(f"AI summary failed: {err}")
        else:
            with st.container(border=True):
                st.markdown("**AI summary** (local AI, on this computer):\n\n" + text)

    st.markdown("##### 💬 Ask your document")
    with st.form(f"ask_{run_id}", clear_on_submit=False, border=False):
        qc = st.columns([5, 1], vertical_alignment="bottom")
        question = qc[0].text_input("Question", placeholder="e.g. What is the total? Who is the consignee? "
                                    "कुल राशि कितनी है?", label_visibility="collapsed", disabled=not ai_ok)
        asked = qc[1].form_submit_button("Ask", width="stretch", disabled=not ai_ok)
    if not ai_ok:
        st.caption(ai_msg)
    st.caption("The local AI answers only from this document's text and names the page. Every number in its answer "
               "is checked against the document, and so is the page it names.")
    if asked and question.strip():
        with st.spinner("The local AI is reading the document..."):
            entry.setdefault("answers", []).insert(0, (question.strip(), LAI.ask(question, S.for_ai(results))))
    for q, a in entry.get("answers", [])[:5]:  # the latest first
        with st.container(border=True):
            st.markdown(f"**Q:** {q}")
            if a["error"]:
                st.error(f"No answer: {a['error']}")
                continue
            st.markdown(a["answer"])
            if a["unchecked"]:
                st.warning("Not found in the document, so check it: " + ", ".join(a["unchecked"])
                           + ". The AI may have worked it out or made it up.")
            for note in a.get("wrong_pages", []):
                st.warning(f"Page reference is wrong: {note}.")
            st.caption(f"Read pages {', '.join(map(str, a['pages'][:20]))}{' ...' if len(a['pages']) > 20 else ''}"
                       + (" (the most relevant parts: the whole document is too long for the AI at once)"
                          if a["partial"] else ""))

# ----------------------------------------------------------------- translation (optional, local AI)
with tab_translation:
    if PUBLIC:
        tr_ok = False
        st.info("Translation uses a local AI model (TranslateGemma, through Ollama) that runs on your own computer, "
                "so it is switched off in this online demo. The README explains the one-time setup on a laptop.")
    else:
        tr_ok, tr_msg = LAI.status()
        (st.caption if tr_ok else st.warning)(tr_msg)
    tc = st.columns([1, 1, 2], vertical_alignment="bottom")
    langs = {c for r in results for c in r.get("languages", [])}   # first offered: a language it isn't all in
    first = next((k for k, t in enumerate(T.TARGETS) if langs != {t}), 0)
    target = tc[0].selectbox("Translate into", T.TARGETS, index=first, format_func=T.name, disabled=not tr_ok)
    translate_now = tc[1].button("🌐 Translate", type="primary", width="stretch", disabled=not tr_ok)
    tc[2].caption("Text already in that language, and numbers or codes, are kept as they are. Every number is "
                  "checked after translation. The first page takes a few seconds longer while the model loads.")
    done_tr = entry.setdefault("translations", {})  # this run's translations, by target language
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
        done_tr[target] = out
    tr_pages = done_tr.get(target)
    if tr_pages:
        n = T.counts(tr_pages.values())
        st.success(f"Translated into {T.name(target)} in {sum(t['seconds'] for t in tr_pages.values()):.1f} s: "
                   f"{n['AI']} part(s) by AI, {n['reused']} reused from earlier, {n['kept']} kept as they were "
                   f"(already {T.name(target)}, or only numbers and codes)"
                   + (f", {n['corrected']} corrected by a person." if n["corrected"] else "."))
        flagged = [f"Page {p}: {f}" for p, t in tr_pages.items() for f in t["flags"]]
        if flagged:
            st.warning("Check by hand:\n" + "\n".join(f"- {f}" for f in flagged))
        st.caption("Each page's translation, next to the original and ready to correct, is in the **📄 Pages** tab.")
        stem = Path(name).stem
        dl = st.columns([1, 1, 2])
        dl[0].download_button("⬇ Translation (TXT)",
                              "\n\n".join(f"=== Page {p} ===\n{t['text']}" for p, t in tr_pages.items()),
                              file_name=f"{stem}_{target}.txt", mime="text/plain")
        with_tr = [dict(r, translation=tr_pages.get(r["page"])) for r in results]
        dl[1].download_button("⬇ Full results (JSON)",
                              json.dumps(P.results_file(with_tr, name), ensure_ascii=False, indent=2),
                              file_name=f"{stem}_results_{target}.json", mime="application/json",
                              help="Everything the pipeline found, with the translation added to each page.")
        show_rebuilt(tr_pages, target, stem)


# ----------------------------------------------------------------- page by page
def correct_translation(r, tr_page):
    """Each part side by side, original → translation, and the translation can be typed over. A person's version is
    used from then on (screen and downloads) and saved for next time; a visitor's only changes their own screen."""
    lang = T.name(tr_page["to"])
    n = st.session_state.pop(f"tr_note_{r['page']}", 0)
    if n:
        st.success(f"{n} part{'s' if n != 1 else ''} corrected. " + (
            "This changes only your own screen and downloads." if learner.readonly else
            "Saved: the same text will be translated your way next time, in any document."))
    with st.expander("✏️ Side by side: check and correct the translation"):
        st.caption(f"Click a cell in the **{lang}** column, type your own translation, then press **Save "
                   "corrections**. Your version is used from then on, also in the downloads. " + (
                       "Visitors' corrections are not saved." if learner.readonly else
                       "It is saved, and the same text is translated your way next time, in any document."))
        version = hashlib.md5(tr_page["text"].encode()).hexdigest()[:8]  # a fresh table after every change
        with st.form(f"trfix_{run_id}_{r['page']}_{tr_page['to']}_{version}", border=False):
            edited = st.data_editor(
                pd.DataFrame([{"Original": p["text"], lang: p["translation"],
                               "How": p["how"] + (" ⚠️" if p.get("flag") else "")} for p in tr_page["parts"]]),
                hide_index=True, width="stretch", num_rows="fixed", disabled=["Original", "How"])
            if st.form_submit_button("💾 Save corrections", type="primary"):
                edits = {}
                for i, p in enumerate(tr_page["parts"]):
                    new = edited.at[i, lang]
                    new = new.strip() if isinstance(new, str) else ""
                    if new and new != p["translation"]:
                        edits[i] = new
                if edits:
                    get_translator().correct_page(tr_page, edits)
                    st.session_state[f"tr_note_{r['page']}"] = len(edits)
                    st.rerun()
                st.info("Nothing was changed. (An emptied cell keeps the translation it had.)")


def show_page(r):
    """Everything about one page: picture, how it was sorted and read, final text, translation, tables, teaching."""
    left, right = st.columns([1, 1.3], gap="large")
    with left:
        view = st.segmented_control("Show", ["Original page", "🌡 How sure (heatmap)"], default="Original page",
                                    key=f"view_{run_id}_{r['page']}", label_visibility="collapsed")
        with st.container(border=True):
            if view and view.startswith("🌡"):
                show_heatmap(r)
            else:
                show_picture(r["page"], "Original page")
        if r["ocr"] and r["ocr"].get("_cleaned_png"):
            with st.expander("What the OCR saw (after OpenCV clean-up)"):
                st.image(r["ocr"]["_cleaned_png"], width="stretch")
    with right:
        st.markdown(f"#### {TYPE_ICON.get(r['type'], '')} Page {r['page']} · {r['type']}")
        st.markdown(" ".join([sure_badge(r)] + [badge(T.name(c), "blue") for c in r["languages"]]
                             + ([badge(f"{len(r['tables'])} table(s)", "violet")] if r["tables"] else [])))
        for flag in r["flags"]:
            st.warning(flag)
        with st.expander("How it was sorted and read"):
            st.markdown(f"**Why {r['type']}:** {r['reason']}")
            sg = r["signals"]
            st.caption(f"Signals → chars: {sg['chars']} · image cover: {sg['image_cover']:.0%} · tables: "
                       f"{sg['tables']} · garbled words: {sg['garbled_share']:.0%}")
            st.markdown("**Route:** " + (" → ".join(r["route"]) or "nothing to extract"))
            if r.get("running"):
                st.caption("Left out as a repeating header/footer: " + " · ".join(
                    f"“{x['text'].replace(chr(10), ' ')}” ({x['where']})" for x in r["running"]))
            if r["ocr"]:
                o = r["ocr"]
                st.caption(f"Read as {o['ocr_language']} · tilt fixed {o['tilt_fixed_deg']:+.1f}° · turned upright "
                           f"{o['turned_deg']}° · " + " · ".join(f"{k} {v} s" for k, v in o["timings"].items()))

        st.markdown("##### Final text")
        if r.get("segments"):
            counts = pd.Series([sgm["source"] for sgm in r["segments"]]).value_counts()
            st.caption("Lines from: " + " · ".join(f"{src} {n}" for src, n in counts.items()) +
                       (f" · {LAI.HANDWRITING_CREDIT}" if any(P.HINDI_READER in src for src in counts.index) else ""))
            st.code(r["final_text"], language=None, wrap_lines=True, height=min(420, 60 + 22 * len(r["segments"])))
            with st.expander("Line by line: where each line came from + confidence"):
                st.dataframe(pd.DataFrame([{"Source": sgm["source"], "Confidence": f"{sgm['conf']:.0f}%",
                                            "Text": sgm["text"]} for sgm in r["segments"]]),
                             hide_index=True, width="stretch")
        else:
            st.caption("No text on this page.")

        for i, t in enumerate(r["tables"], 1):
            st.markdown(f"##### 📊 Table {i}")
            rows_ = t["rows"]
            df = (pd.DataFrame(rows_[1:], columns=[c_ or f"col{j}" for j, c_ in enumerate(rows_[0])])
                  if len(rows_) > 1 else pd.DataFrame(rows_))
            st.dataframe(df, hide_index=True, width="stretch")

        tr_page = tr_pages.get(r["page"]) if tr_pages else None
        if tr_page:
            st.markdown(f"##### 🌐 Translation into {T.name(tr_page['to'])}")
            if tr_page["text"].strip():
                st.code(tr_page["text"], language=None, wrap_lines=True,
                        height=min(420, 60 + 22 * max(1, len(tr_page["parts"]))))
            else:
                st.caption("Nothing to translate on this page.")
            for fl in tr_page["flags"]:
                st.warning(fl)
            if tr_page["parts"]:
                correct_translation(r, tr_page)

        if r["type"] not in TYPES:  # a page that could not be read: nothing to correct
            return
        taught = st.session_state.pop(f"taught_{run_id}_{r['page']}", None)   # just saved: shown open, with the result
        with st.expander("✏️ Teach the system (correct this page)", expanded=bool(taught)):
            if learner.readonly:
                st.caption("Switched off for visitors (online demo and shared link), so one visitor can't change "
                           "results for everyone else. It works in the owner's own copy.")
            with st.form(f"teach_{run_id}_{r['page']}"):
                new_type = st.selectbox("Correct page type", TYPES, index=TYPES.index(r["type"]))
                new_text = st.text_area("Correct text (fix any wrong words)", r["final_text"], height=220)
                if st.form_submit_button("Save correction", type="primary", disabled=learner.readonly):
                    st.session_state[f"taught_{run_id}_{r['page']}"] = learner.save_feedback(name, r, new_type, new_text)
                    st.rerun()   # the sidebar is drawn before this form: a fresh run lists the correction there at once
            for msg in taught or []:
                st.success(msg)
            if taught:
                st.caption("Run the pipeline again to see it applied.")


def page_label(r):
    return f"{TYPE_ICON.get(r['type'], '')} Page {r['page']}" + (" ⚠️" if needs_check(r) else "")


with tab_pages:
    if len(results) <= 8:  # a short document: one tab per page
        for tab, r in zip(st.tabs([page_label(r) for r in results], key=f"page_tabs_{run_id}", on_change="rerun"),
                          results):
            with tab:
                show_page(r)
    else:  # a long document: show one page at a time (50 tabs would make the screen slow to draw and to use)
        review = [i for i, r in enumerate(results) if needs_check(r)]
        c = st.columns([2, 3], vertical_alignment="bottom")
        only_review = c[1].toggle(f"Only pages that need a check ({len(review)})", value=False, disabled=not review,
                                  key=f"only_review_{run_id}")
        shown = review if only_review and review else list(range(len(results)))
        i = c[0].selectbox("Show page", shown, format_func=lambda i: page_label(results[i]) + f" · {results[i]['type']}",
                           key=f"page_pick_{run_id}_{only_review}")
        show_page(results[i])
