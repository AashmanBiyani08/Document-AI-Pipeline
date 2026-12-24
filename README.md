# Document AI pipeline (internship project)

Takes PDFs and images, sorts every page (text / table / scanned / mixed / image / blank), pulls out the text and
tables with the right tool, reads scans and photos with an OCR "ladder" (ruled tables in scans too), works out the
language, learns from corrections, summarises the document, finds its main fields, hides personal data and
translates it, then writes the translation back into the page in the original layout. All of it runs on your own
computer, free, including the AI models.

**Try it online, nothing to install:** https://document-ai-pipeline.streamlit.app (demo mode: uploaded files are not stored; up to 10 pages per file; please use test documents only)

Project plan (goals, timeline, targets): `Plan.docx` · Every decision, with the numbers behind it: `notes/decision_log.md` ·
Final test results, speed, cost and where it still fails: `notes/results.md` · Demo video script: `notes/demo_script.md`

## How it works (one page)
```
PDF / image ─▶ 1 Intake ─▶ 2 Sort page ─┬─ text / table ─▶ read text + tables straight from the PDF (exact, instant)
                                        ├─ scanned / photo / garbled ─▶ OpenCV clean-up ─▶ OCR ladder:
                                        │      Tesseract ─(unsure, stopped after 12 s, or part of the page unread)─▶ PaddleOCR
                                        │      ─(unsure lines)─▶ handwriting: IndicOCR for Hindi (optional), TrOCR for English
                                        │      ─(optional)─▶ local AI re-reads the page ─▶ flag for a person
                                        │      ruled tables: OpenCV finds the grid, each word read goes in its cell
                                        └─ mixed ─▶ both
            ─▶ final text per page (each line tagged with its source) ─▶ language ─▶ JSON / summary / main fields
Reading order: two columns of running text are read left column first; a header or footer repeated on most pages of a
document (3+ pages) is set aside, not mixed into each page's text
            ─▶ translate (optional, local AI: skip same-language text, reuse saved translations, check every number)
            ─▶ translated PDF in the original layout: text removed and rewritten in the same boxes; on scans and on
               pictures, the old writing painted over with the paper's colour; the screen numbers each part on both pages
Also: hide personal data (Aadhaar, PAN, phone, bank, e-mail) in a copy · Excel / Word export · a heatmap of how sure
each line is · compare two documents · ask your document (local AI) · pictures saved with their place · dashboard
Learning: corrections → word fixes + retrained sorter (each can be taken back with "forget" in the sidebar) · OCR outcomes → router that skips Tesseract on hard pages
Speed: on a computer 4 pages are read (OCR) at the same time, in threads; PDF work and learning stay in one thread
```

## Folders
| | |
|---|---|
| `samples/` | 20 test documents, `labels.csv` (right page types) and `truth/` (right text of scanned pages) |
| `samples/big/` | `bundle_50.pdf`: one 50-page file with every kind of page (for testing a big upload), with its own `labels.csv` and `truth/` |
| `src/pipeline.py` | the pipeline: intake, sorting, extraction, OCR ladder, language, final text |
| `src/learning.py` | everything that learns: word fixes, page sorter, OCR router, cache, history |
| `src/summary.py` | quick summary without AI (keyword clues, patterns, most-used words) |
| `src/local_ai.py` | the local AI models (through Ollama): setup, AI summary, re-reading hard pages |
| `src/translate.py` | translation (step 6), with the local AI |
| `src/rebuild.py` | the translated PDF in the original layout (step 7) |
| `src/fields.py` | the main fields of invoices, bank statements, lorry receipts (bilty) and ID (KYC) forms, with checks (ID numbers are shown hidden, all but the last 4) |
| `src/mask.py` | finds personal data and hides it (text and a PDF copy) |
| `src/export.py` | results as Excel (.xlsx) and Word (.docx) |
| `src/heatmap.py` | the page coloured by how sure each line is |
| `src/compare.py` | two documents side by side: fields, GSTINs, lines only in one |
| `src/pictures.py` | the pictures inside a PDF (logos, stamps, photos), with their place |
| `src/dashboard.py` | totals of everything processed: pages by type and tool, time, cost, typing time saved |
| `src/evaluate.py` | the final test: every measure in the plan against answer keys |
| `src/app.py` | demo screen (Streamlit) |
| `src/batch.py` | process a whole folder |
| `src/benchmark.py` | scores each OCR route against the answer keys |
| `src/check_tools.py` | checks every tool works · `src/test.py` first page measurements |
| `src/make_samples.py` | rebuilds the samples and answer keys · `src/make_bundle.py` rebuilds the 50-page bundle |
| `output/`, `data/` | made by the scripts (not on GitHub; `data/` holds what the system learned) |

## How to run (VS Code terminal, inside this folder)
The terminal line should start with `(.venv)`. If not: `source .venv/bin/activate`

| What | Command |
|---|---|
| Demo screen | `streamlit run src/app.py` → http://localhost:8501 (stop: Ctrl+C) · upload your own file, or open "Try a test sample" in the sidebar · files over 25 MB: add `--server.maxUploadSize 200` |
| A whole folder | `python src/batch.py "path/to/folder"` (default: the samples) · add `--translate en` to translate too · `--mode Tesseract` or `--mode PaddleOCR` picks the OCR for scans · a file that can't be opened is skipped |
| Translate one file | `python src/translate.py sample_12.pdf` · into another language: `--to hi` |
| Set up the local AI (once) | `python src/local_ai.py --setup` · are the models ready: `python src/local_ai.py` |
| Translated PDF (original layout) | `python src/rebuild.py sample_02.pdf --to hi` → `output/translated/` (needs the local AI) |
| Hide personal data | `python src/mask.py sample_19.pdf` → `output/masked/` (or `batch.py FOLDER --mask`) |
| Main fields | `python src/fields.py samples/sample_04.pdf` · how many are right on the samples: `python src/fields.py --score` |
| Excel and Word | `python src/export.py samples/sample_04.pdf` → `output/export/` (or `batch.py FOLDER --export`) |
| Heatmap | `python src/heatmap.py samples/sample_08.pdf` → `output/heatmap/` |
| Compare two files | `python src/compare.py samples/sample_04.pdf samples/sample_08.pdf` |
| Save the pictures | `python src/pictures.py samples/sample_15.pdf` → `output/pictures/` |
| Dashboard totals | `python src/dashboard.py` · add your typing speed (words a minute) to see the typing time saved, e.g. `python src/dashboard.py WPM` |
| Final test (all measures) | `python src/evaluate.py` (about 3 minutes; `--quick`: the 20 samples only) → `output/evaluation.json` |
| Score the OCR | `python src/benchmark.py` |
| Let it practise / retrain | `python src/learning.py --practice` · show what it learned: `python src/learning.py` |
| Check all tools | `python src/check_tools.py` |

A file that can't be used (empty, damaged or cut short, another kind of file renamed to `.pdf`, or a PDF locked with a
password) gets a plain message saying what is wrong, and the Run button stays greyed out. A page that breaks while
being read is flagged "check it by hand" and the rest of the document is still read.

**The results file** (⬇ Download results (JSON) on the screen, or `output/batch/NAME.json` from `batch.py`) holds
`file`, `pipeline_version`, `units` and `pages`. `units` says what each number means: `bbox` is where text read from
the PDF sits, in points from the page's top left corner; `box` is where text read by OCR sits, in pixels of the cleaned
page picture (its size is in `ocr.size`); `size` is the letter size in points; `conf` is how sure the reading is (%);
`language` is a code such as en or hi, or "-" when there was too little text to tell. Each page has its type and why
(`type`, `reason`), the measurements it was sorted by (`signals`), its final text, its languages, its segments (each
piece of text with its source, place, confidence and language), its tables as rows, its flags (what to check by hand)
and its route (every step taken).

## Local AI (free, on your own computer)
Two open AI models, and a third if you add it, run on your own computer through [Ollama](https://ollama.com): free,
they work offline, and the document never leaves the computer.

| Model | Used for |
|---|---|
| **TranslateGemma 4B** (Google: Gemma 3 trained for translation, 55 languages) | 🌐 Translate every page into English, Hindi, Tamil, Chinese, French, Spanish or German |
| **Qwen3-VL 4B** (Qwen team: also reads pictures; Apache 2.0 licence) | AI summary, and re-reading pages the OCR ladder is still unsure about |
| **IndicOCR 0.8B** (optional. Built with IndicOCR from Bodhan AI / AI4Bharat; Indic Open Model License 1.0) | Hindi handwriting: lines of a scan the readers are unsure about |

One-time setup (Mac):
```
brew install ollama
python src/local_ai.py --setup    # downloads both models once (5.5 GB), checks them, adds them to Ollama
```
Only one of them: `--setup translation` (2.5 GB) or `--setup assistant` (3 GB). The Hindi handwriting model is added
with `--setup handwriting` (0.9 GB). The demo screen starts Ollama by
itself. (Not `ollama pull translategemma:4b`: Ollama's own copy is packaged for its older engine, and current
Ollama cannot load it. `--setup` installs the models as llama.cpp files from Hugging Face instead.)

- **Translation** (`src/translate.py`, the **🌐 Translate** button, `batch.py --translate`): each page is cut into
  parts (a PDF paragraph, or a line of a scan; scan lines of one paragraph are joined so the model sees whole
  sentences). Parts already in the target language and parts with no words (amounts, dates, codes) are kept as they
  are (a whole sentence in another language inside such a part is still translated); translations are saved in `data/translations.jsonl` and reused; every number in the original must still be in
  the translation, otherwise it tries again and then flags the part for a person. A translation can be corrected by
  hand (✏️ Side by side, under each page): the correction is used from then on, in any document, and **forget** in
  the sidebar takes it back.
- **AI summary** (button in the demo screen): a short written summary (what the document is, key facts, what
  needs attention). It is told never to repeat ID numbers; in tests it never did, also on the fake KYC form.
- **Re-reading hard pages** (switch in the sidebar): when Tesseract, PaddleOCR and TrOCR are still below 75% sure,
  Qwen3-VL reads the page picture. It gives no confidence score, so such pages keep a "check important values by
  hand" note.
- **Hindi handwriting** (works by itself once the model is added): when PaddleOCR is unsure of a line, IndicOCR reads
  it again, and its reading is kept only if it is clearly surer. It also reads printed Hindi on pages read as English.
  It can still misread a name into another real-looking one, so whatever it reads is marked "check it".

Memory while in use: about 3 GB for the translator, about 6 GB for Qwen3-VL, about 1.3 GB for IndicOCR. When the app starts Ollama itself
(the usual case), only one model is kept in memory at a time; a model is let go after 5 minutes without use.
Not available in the online demo.

## Online demo (Streamlit Community Cloud)
Live at **https://document-ai-pipeline.streamlit.app**. The app is hosted from this repository: Streamlit Community Cloud installs `requirements.txt` (Python packages)
and `packages.txt` (Tesseract and its languages) and runs `src/app.py`. Online it runs in **demo mode**:
- uploaded files are processed and never stored; visitors cannot teach the system (no one changes results for others);
- up to 10 pages and 25 MB per file;
- the handwriting models (TrOCR, IndicOCR) are left out (memory limit of the free host); PaddleOCR still reads handwriting;
- the local AI (translation and the translated PDF, AI summary, ask your document, re-reading hard pages) is
  switched off: its models need a few GB of memory, more than the free host has;
- it sleeps after 12 hours without visitors; anyone opening the link can wake it (takes a minute or two).

## Share it with every feature (a link from your laptop)
The online demo is always on, but leaves out the local AI. To let other people use everything (translation, AI
summary, handwriting, 4 pages at a time), share the app from your laptop through a free Cloudflare link:
```
brew install cloudflared     # once
./share.sh                   # prints a link and an access code to send; Ctrl+C stops sharing
```
- Visitors change nothing: their files, corrections and translations are not kept, and what the system learned
  stays as it is. The lists of your learned word fixes, translation corrections and page-type corrections are hidden from them. They need the access code (`./share.sh mycode` picks your own).
- The link works only while the laptop is on and `share.sh` runs (it keeps the laptop awake), and it is new every
  time. Everyone uses your laptop, so with several people at once it gets slower.

## Setting up on another computer (macOS)
```
brew install python@3.11 tesseract tesseract-lang ghostscript
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                  # the app (same as the online demo)
pip install -r requirements-extra.txt            # + handwriting model, table checks
# Camelot (in the extras) pulls in a second OpenCV package that clashes with PaddleOCR's - keep only one:
pip uninstall -y opencv-python opencv-python-headless
pip install --force-reinstall --no-deps opencv-contrib-python==4.10.0.84
python src/check_tools.py      # first run downloads the PaddleOCR and TrOCR models
# optional, the local AI (translation, AI summary):  brew install ollama  then  python src/local_ai.py --setup
```
`requirements-lock-mac.txt` lists the exact version of every package on the original Mac.
