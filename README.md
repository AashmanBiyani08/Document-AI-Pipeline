# Document AI pipeline (internship project)

Takes PDFs and images, sorts every page (text / table / scanned / mixed / image / blank), pulls out the text and
tables with the right tool, reads scans and photos with an OCR "ladder", works out the language, learns from
corrections, and can summarise the document. Translation and layout rebuilding come next (Phase 3).

**Try it online, nothing to install:** https://document-ai-pipeline.streamlit.app (demo mode: uploaded files are not stored; up to 10 pages per file; please use test documents only)

Project plan (goals, timeline, targets): `Plan.docx` · Every decision, with the numbers behind it: `notes/decision_log.md`

## How it works (one page)
```
PDF / image ─▶ 1 Intake ─▶ 2 Sort page ─┬─ text / table ─▶ read text + tables straight from the PDF (exact, instant)
                                        ├─ scanned / photo / garbled ─▶ OpenCV clean-up ─▶ OCR ladder:
                                        │      Tesseract ─(unsure)─▶ PaddleOCR ─(unsure lines)─▶ TrOCR handwriting
                                        │      ─(optional)─▶ Claude ─(still unsure)─▶ flag for a person
                                        └─ mixed ─▶ both
            ─▶ final text per page (each line tagged with its source) ─▶ language ─▶ JSON / summary
Learning: corrections → word fixes + retrained sorter · OCR outcomes → router that skips Tesseract on hard pages
```

## Folders
| | |
|---|---|
| `samples/` | 20 test documents, `labels.csv` (right page types) and `truth/` (right text of scanned pages) |
| `src/pipeline.py` | the pipeline: intake, sorting, extraction, OCR ladder, language, final text |
| `src/learning.py` | everything that learns: word fixes, page sorter, OCR router, cache, history |
| `src/summary.py` | free offline summary · `src/ai.py` optional Claude summary / page reading |
| `src/app.py` | demo screen (Streamlit) |
| `src/batch.py` | process a whole folder |
| `src/benchmark.py` | scores each OCR route against the answer keys |
| `src/check_tools.py` | checks every tool works · `src/test.py` first page measurements |
| `src/make_samples.py` | rebuilds the samples and answer keys |
| `output/`, `data/` | made by the scripts (not on GitHub; `data/` holds what the system learned) |

## How to run (VS Code terminal, inside this folder)
The terminal line should start with `(.venv)`. If not: `source .venv/bin/activate`

| What | Command |
|---|---|
| Demo screen | `streamlit run src/app.py` → http://localhost:8501 (stop: Ctrl+C) |
| A whole folder | `python src/batch.py "path/to/folder"` (default: the samples) |
| Score the OCR | `python src/benchmark.py` |
| Let it practise / retrain | `python src/learning.py --practice` · show what it learned: `python src/learning.py` |
| Check all tools | `python src/check_tools.py` |

## Optional: Claude features (paid)
AI summary and "ask Claude to read unsure pages" need an Anthropic API key (console.anthropic.com).
They are off without one and nothing is sent anywhere. To turn them on, before starting the demo screen:
```
export ANTHROPIC_API_KEY="sk-ant-..."
```

## Online demo (Streamlit Community Cloud)
Live at **https://document-ai-pipeline.streamlit.app**. The app is hosted from this repository: Streamlit Community Cloud installs `requirements.txt` (Python packages)
and `packages.txt` (Tesseract and its languages) and runs `src/app.py`. Online it runs in **demo mode**:
- uploaded files are processed and never stored; visitors cannot teach the system (no one changes results for others);
- up to 10 pages and 25 MB per file;
- the TrOCR handwriting model is left out (memory limit of the free host); PaddleOCR still reads handwriting;
- it sleeps after 12 hours without visitors; anyone opening the link can wake it (takes a minute or two).

## Setting up on another computer (macOS)
```
brew install python@3.11 tesseract tesseract-lang ghostscript
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                  # the app (same as the online demo)
pip install -r requirements-extra.txt            # + handwriting model, table checks, Claude (optional)
# Camelot (in the extras) pulls in a second OpenCV package that clashes with PaddleOCR's - keep only one:
pip uninstall -y opencv-python opencv-python-headless
pip install --force-reinstall --no-deps opencv-contrib-python==4.10.0.84
python src/check_tools.py      # first run downloads the PaddleOCR and TrOCR models
```
`requirements-lock-mac.txt` lists the exact version of every package on the original Mac.
