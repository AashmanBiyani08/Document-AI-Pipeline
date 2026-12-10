# Demo video script (about 8 minutes)

A screen recording of the full app on the laptop (`streamlit run src/app.py`), so the local AI parts work. Use only
the test samples on screen: never real documents (they hold real names, phone numbers and GSTINs).
Before recording: run each step once, so the AI models are loaded and nothing waits on camera.

| # | Show | Where in the app | What to say (one or two sentences) |
|---|---|---|---|
| 1 | The start screen | open http://localhost:8501 | "It reads any PDF or photo, page by page, on this laptop, for free. Every page is sorted first, then read with the right tool." |
| 2 | A typed invoice | sidebar: Or try a test sample → `sample_04.pdf` → ▶ Run pipeline | "A digital page is copied straight from the PDF, so it is exact and takes a tenth of a second." |
| 3 | Main fields | 📝 Summary tab → Main fields | "It finds the invoice number, date, GSTIN and totals from the labels, and checks that the totals add up." |
| 4 | Downloads | 📋 Overview → ⬇ Excel / ⬇ Word | "Tables go to Excel with numbers as numbers; the text and tables go to Word." |
| 5 | A messy scan | sample `sample_08.pdf` → ▶ Run pipeline | "A crooked, yellowed scan: it is cleaned up and straightened, then read by Tesseract, and by PaddleOCR when Tesseract is unsure." |
| 6 | Its table | 📄 Pages tab → the page → 📊 Table 1 | "The table's ruling lines are found in the picture, and each word goes into its cell." |
| 7 | How sure it is | 📄 Pages → Show: 🌡 How sure (heatmap) | "Green is sure, amber fairly sure, red unsure: a person knows where to look." |
| 8 | A phone photo | sample `sample_20.jpg` | "The paper is cut out of the photo background before reading." |
| 9 | Hindi | sample `sample_14.pdf` (a scanned Hindi notice) → 🌐 Translation → Translate into English → 🌐 Translate | "Translation runs on a local AI model. Every number must survive the translation, or the part is flagged." |
| 10 | The translated PDF | 🌐 Translation → 📄 Make the translated PDF → 🔦 Highlight matching parts | "The translation is written back into the page, in the paper's own shade, and each part is numbered on both sides." |
| 11 | Ask your document | 📝 Summary → 💬 Ask your document: "What is the total?" | "The AI answers from the document and names the page; any number it gives that is not in the document is flagged." |
| 12 | Personal data | sample `sample_19.pdf` → 📝 Summary → 🔒 Make a masked copy | "Aadhaar, PAN, phone, email and bank details are found and removed from the PDF, not just covered." |
| 13 | Compare | read `sample_04.pdf`, then `sample_08.pdf` → 🔀 Compare | "Two documents side by side: which fields agree, which lines are only in one." |
| 14 | Dashboard | 📊 Dashboard | "Everything processed so far: pages by type and by the tool that read them, time per page, cost (zero: nothing is paid), and the typing time saved at your own typing speed." |
| 15 | The numbers | `python src/evaluate.py` in the terminal (or show `output/evaluation.json`) | "Every number in the report comes from answer keys: page sorting, OCR, text, tables, languages, personal data and fields." |

Close with: "Everything runs on this laptop, free and offline; the online demo has every step except the local AI."
