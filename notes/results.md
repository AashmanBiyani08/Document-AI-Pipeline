# Results: accuracy, speed and cost (pipeline 1.8, 10 Dec 2026)

Every number below comes from `python src/evaluate.py`, which reads all 21 test files (79 pages: the 20 samples and
the 50-page bundle) and compares each result with an answer key. Nothing was typed in by hand. The full numbers are in
`output/evaluation.json`, and page by page in `output/evaluation_pages.csv` (made by the script, not on GitHub).

Settings: the defaults (Auto OCR ladder, no local-AI re-read, 4 pages read at the same time). Computer: Apple M4,
10 cores, 16 GB memory.

## Accuracy against the plan's targets

| Measure | How it is scored | Plan target | Result |
|---|---|---|---|
| Page sorting | page type vs `labels.csv`, all 79 pages | set after the first test | 100% (79/79) |
| Language detection | the languages of each page vs `labels.csv` | 95% | 96.2% (76/79): met |
| OCR (scans and photos) | letter-by-letter likeness to the 35 typed answer keys | 90% | 95.45%: met (4 pages below 90%) |
| Text extraction (normal PDFs) | likeness of the extracted text to the text the sample was made from, 18 text pages | 98% | 99.05%: met |
| Table extraction, all | cells with the right text in the right row and column, 27 tables | 90% | 94.2% (1,267/1,345 cells): met |
| ... digital tables | 16 tables | 90% | 100% (834/834) |
| ... scanned tables | 11 tables | 90% | 84.7% (433/511): **not met** |
| Personal data | planted values (Aadhaar, PAN, phone, e-mail, bank account, IFSC) found and hidden | reported | 18/18 found and hidden (sample_19 and its 2 copies in the bundle) |
| Main fields | invoice and statement fields vs `samples/truth/fields.json` | reported | 31 right, 1 close, 0 wrong, 0 missing |

Where the answers come from: the page types and languages were written when the samples were designed
(`labels.csv`); the OCR answer keys are the sentences the samples were made from (`truth/`); the text and table
answers are taken from the HTML that `make_samples.py` draws each page from (the script draws the samples again in
memory and first checks that every page is identical to the sample file); the personal data values are the ones
planted in sample_19 (`samples/truth/personal_data.json`).

## Speed

| | Pages | Time |
|---|---|---|
| All 79 pages, 4 at a time | 79 | 174.2 s of reading: 2.21 s a page |
| Pages read straight from the PDF (no OCR), average | 32 | 1.14 s (slowest 4.77 s) |
| Pages read with OCR, average | 47 | 11.32 s (slowest 43.12 s) |

The 47 OCR pages are the 37 scanned pages and photos, 2 scanned blank pages, and 8 digital pages the pipeline also
read with OCR (sample_10 mixed, sample_12 Hindi, sample_13 Hindi and English, sample_17 Tamil, and their copies in the
bundle). The per-page averages were measured while 4 pages were read at the same time, so a page's time includes
waiting for the processor. Read on its own, a digital sample takes 0.1 to 0.6 s per file (the "read" lines of the same
run). The whole test, with drawing the samples again and the scoring, took 180.5 s.

## Cost per page

₹0. Every step runs on this computer with free, open tools: PyMuPDF, OpenCV, Tesseract, PaddleOCR, TrOCR, and the
local AI models (TranslateGemma 4B and Qwen3-VL 4B through Ollama). No paid service is called anywhere in the code.
Electricity is not counted. The dashboard shows the same: cost per page ₹0, and the typing time saved once you type
your own typing speed (no speed is assumed).

## Where it still fails, and why

The plan asks for where the system still fails, for which kinds of documents, and what would fix it. Each cause
below was checked on the page itself (the cells or characters that differ from the answer), not guessed from a score.

**1. Tables in scans: 84.7% of cells, below the 90% target**
- *A table without ruling lines* (bundle page 32, a photocopy of the borderless price list sample_06): 0 of 39 cells.
  The table finder for scans looks for ruling lines; with none, the page is read as plain text. On the digital
  sample_06 the same table is found from how its words line up (39 of 39).
  *Would fix it:* when a scan has no ruling lines, put the words in columns by where they line up, as is done for
  digital PDFs.
- *Specks on copies read as marks* (bundle pages 21, 24, 28, 30 and 41: copies of sample_16, sample_05 and sample_04):
  a speck next to or inside a word is read as a dot, comma or other mark: "P.acking tape", "40." for 40, ".2,794.28",
  "1.19,220.83" for 119,220.83, "; LM7-W ;". On the worst copies letters slip too: "Descriptior", "Amfount", "Wei" for
  "Weiß", "BRO" for "FR" (7 of 12 cells on pages 21 and 24). The rule added in 1.8 puts right an amount with two
  decimal points, but not a dot read after the first digit.
  *Would fix it:* compare each cell with the rest of its column (a column of whole numbers should not hold "40.", an
  amount has one decimal point and commas in groups of three) and clean what does not fit.
- *Small digits in the "#" column* (sample_08, the scanned invoice, and its bundle copy page 31: 32 of 36 cells each):
  1 read as "A:" and 2 as "(2"; also "Packing tape. brown" and "1m × 50m" for "1m x 50m".
  *Would fix it:* read again, with digits only, a cell whose column holds numbers everywhere else.
- *The yellowed Hindi copy* (bundle page 34): 9 of 17 cells; the Hindi half of each cell is lost (see 2).

**2. OCR: 95.45% on average (target met), but 4 of the 35 pages are below 90%**
- *Bundle page 34, an old yellowed copy of the Hindi and English sample_13: 65%.* The script check found Latin letters
  on the yellowed page, so the English readers were used; they turn the Hindi words into junk (a Chinese character
  in one cell), and PaddleOCR was 96% sure of them, so the page was not flagged. Its language came out as English
  only.
  *Would fix it:* count how many real words a reading has, and read the page again with the Hindi readers when a
  reading that is sure of itself has few real words.
- *The phone photo of a thermal receipt* (sample_20.jpg: 80.6%; its bundle copy page 20: 80.5%) and *an old yellowed
  copy of the KYC form* (bundle page 14: 81.3%): the hardest pictures in the set (a photo turned 7°, with a shadow and
  uneven light; a faded, yellowed copy).
  *Would fix it:* try the local-AI re-read on such pages (switched off in this test, which uses the defaults) and
  measure whether it helps.

**3. Languages: 76 of 79 pages right (target met)**
- *Photo pages with a short caption* (sample_11 page 4 and its bundle copy page 10) get no language: a page needs 40
  letters of real words before its language is judged, and a caption is shorter.
  *Would fix it:* give such a page the language of the rest of its document, marked as a guess.
- Bundle page 34: see 2.

**4. Text extraction: 99.05% (target met), with 6 pages at 97%**
- *Tamil* (sample_17 and its bundle copy page 6): Tesseract puts an invisible character, U+200C ("zero-width
  non-joiner"), after every Tamil pulli (்): 53 on this page. The page looks the same on screen, but a search for a word
  can miss it; with those characters taken out the page scores 100%.
  *Would fix it:* remove U+200C after a Tamil pulli, where it changes nothing on screen. (Not removed everywhere: in
  Hindi the same character changes how letters join.)
- *A handbook's header and footer inside the 50-page bundle* (pages 36 to 39, the 4 pages of sample_02): a line counts
  as a header or footer when it repeats on at least 60% of a file's pages. In the bundle these lines are on 4 of 50
  pages, so they stay in those pages' text; sample_02 on its own scores 100% on the same pages, and putting the lines
  back gives exactly the bundle's 97.15 to 97.17%.
  *Would fix it:* find where each document starts inside a bundle (for example "Page 1 of 4" starting again) and look
  for repeated lines within each one.

**5. Main fields: 31 right, 1 close**
- sample_08 (a scanned invoice): the payment terms read "bank transfer wthin 30 days", one letter lost in the scan.
  *Would fix it:* a person's correction of the word, which is learned and used from then on.

**6. Personal data: nothing missed; 3 finds nobody planted, all right**
- The sample bank statement (sample_05 and its 2 bundle copies) shows "Savings A/c 0000 1234 5678 (SAMPLE)". It has
  the form of a bank account number, so finding and hiding it is right, not a false alarm.

**Known from earlier tests, not measured by this script**
- A table that runs over two pages stays two tables (sample_05); joining them is not built.
- On a page with real PDF text, the pictures are read only when the page is sorted as mixed (`pipeline.py`), so the
  text of the red stamp on sample_15, a table page, is not in the results.

## Checked by eye, not by the script

Three translated PDFs were made with the local AI, and every page was looked at beside its original (10 Dec, in a
scratch copy of the project):

| Sample | Into | Parts written | Seen |
|---|---|---|---|
| sample_02 (a 4-page handbook, digital) | Hindi | 51, on 4 pages | each part in its place; the footer "Page 1 of 4" on page 1 stays in English: its translation lost a number, so the original was kept and listed as "check by hand" |
| sample_14 (a scanned Hindi notice) | English | 9, on 1 page | the paragraphs in their order and places; the English lines are longer than the Hindi ones, and two of them reach the right edge of the page |
| sample_10 (a brochure whose banner and cards are pictures) | Hindi | 9, on 1 page | the banner and both cards translated in place; on a picture with a colour gradient the cover is one flat colour, so a band shows behind each translated line |

Two faults found this way were put right with general rules (`parts_of` in `translate.py`) and checked again on the
same three files:
- On sample_10 the titles of the two cards were joined to the banner's subtitle into one part, and the cover was
  painted across both cards. A line read by OCR now joins the line before it only when it starts at most one line
  height below it (`JOIN_GAP`) and overlaps it from side to side, that is, in the same column.
- On sample_14 specks read as "..." at the end of a line looked like the end of a sentence, so the sentence's last
  word became a part of its own (translated as "will go"); a speck read as "." also stood before a translated title.
  Marks alone at the start or end of an OCR line (`LONE_MARKS`) are now left out of the part.

The shadow of the banner's text also showed just outside the cover: the cover now reaches 20% of the line's height
past the OCR box (`PAINT_PAD` in `rebuild.py`; it was 10%).

On the screen (screen test `app_light`: sample_14 into English, sample_10 into Hindi), 🔦 Highlight matching parts is
on when there are parts to match. For the scan, the original is shown as the straightened picture the OCR read, with
numbered boxes, beside the translation; switched off, both pages are shown plainly. No error in either.
