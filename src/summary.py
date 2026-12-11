"""
summary.py - a quick summary of a processed document, made on this computer (free, instant, nothing sent anywhere).

It does NOT understand the text like an AI would; it uses simple, explainable clues:
  * document type  - keyword clues (e.g. "tax invoice", "closing balance", "signature")
  * key facts      - dates, totals and amounts found with patterns
  * main fields    - invoice no., dates, GSTIN, totals; G.R. no., consignor, consignee ... on a bilty (fields.py)
  * personal data  - Aadhaar / PAN / phone / bank details / email (found by mask.py; values never shown)
  * key sentences  - the sentences that use the document's most frequent words
For a real written summary, use the optional AI summary (local_ai.py: free, on this computer).
"""

import re
from collections import Counter

import fields

from translate import name as lang_name  # language code -> name, as on the rest of the screen

EDGE_MARKS = " /|\\-–—•·*,;:"  # never the first or last character of a title

DOC_TYPES = {
    "Lorry receipt / bilty": ["consignor", "consignee", "consignment note", "lorry receipt", "bilty", "bilti", "बिल्टी",
                              "g.r. no", "gr no", "said to contain", "transporter id", "freight", "भेजने वाला",
                              "पाने वाला", "e-way", "private marka", "माल प्राप्ति रसीद", "ट्रांसपोर्ट", "transport"],
    "Invoice": ["tax invoice", "invoice", "bill to", "due:", "payment by", "commercial invoice", "发票", "合计"],
    "Bank statement": ["statement of account", "opening balance", "closing balance", "withdrawal", "deposit"],
    "Receipt": ["bill:", "thank you", "visit again", "cgst", "sgst", "upi paid", "cash", "change due"],
    "KYC / identity form": ["kyc", "aadhaar", "pan", "ifsc", "date of birth"],
    "Form": ["form", "signature", "office use only", "name", "request"],
    "Price list": ["price list", "prices in", "valid from", "minimum order"],
    "Notice / announcement": ["notice", "सूचना", "members are requested", "general meeting"],
    "Report": ["report", "quarter", "रिपोर्ट", "அறிக்கை", "financial year"],
    "Product sheet": ["product sheet", "fiche produit", "produktblatt", "ficha", "garantie"],
    "Brochure / advert": ["book at", "retreat", "% off", "breakfast included", "why stay"],
    "Delivery note": ["delivery challan", "goods received", "delivery"],
    "Handbook / policy": ["handbook", "policy", "section", "employee"],
    "Order": ["order", "ऑर्डर", "quantity", "qty"],
}

MONTHS = "jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec"
DATE = re.compile(rf"\b\d{{1,2}}[-/.]\d{{1,2}}[-/.]\d{{2,4}}\b|\b\d{{4}}-\d{{2}}-\d{{2}}\b|"
                  rf"\b\d{{1,2}}\s(?:{MONTHS})[a-z]*\s\d{{4}}\b", re.I)
TOTAL_WORDS = re.compile(r"(?i)\b(total|grand total|closing balance|amount due|कुल)\b|合计")
NUMBER = re.compile(r"\d[\d,]*\.\d{2}\b|\d{1,3}(?:,\d{2,3})+\b")
STOP = set("the a an and or of to in on for with by at from is are was were be this that it as our we you your "
           "will has have had not all more per its their they them which who can any into than also".split())


def guess_type(text):
    """Keyword clues; a clue in the title (first 3 lines) counts 3x, because titles say what a document is."""
    low = text.lower()
    title = " ".join([ln for ln in low.splitlines() if ln.strip()][:3])
    scores = {name: sum((k in low) + 3 * (k in title) for k in keys) for name, keys in DOC_TYPES.items()}
    best = max(scores, key=scores.get)
    return (best, scores[best]) if scores[best] >= 2 else ("Document", 0)


def key_facts(pages):
    facts = []
    full = "\n".join(p["final_text"] for p in pages)
    dates = list(dict.fromkeys(DATE.findall(full)))
    if dates:
        facts.append("Dates mentioned: " + ", ".join(dates[:5]) + (" ..." if len(dates) > 5 else ""))
    for p in pages:  # lines that name a total, with the number on them
        for line in p["final_text"].splitlines():
            if TOTAL_WORDS.search(line) and NUMBER.search(line):
                facts.append(f"Page {p['page']}: {line.strip()[:90]}")
    for p in pages:  # totals often sit in the last row of a table
        for t in p.get("tables", []):
            for row in t["rows"]:
                cells = " ".join(c for c in row if c)
                if TOTAL_WORDS.search(cells) and NUMBER.search(cells):
                    facts.append(f"Page {p['page']} table: {cells[:90]}")
    return list(dict.fromkeys(facts))[:8]


def personal_data(text):
    """The kinds of personal data in the text (mask.py finds them, with the official checks; it also hides them)."""
    import mask
    return mask.kinds(text)


TABLE_ROW = 0.6  # a line whose words are mostly (60%+) words of the document's table cells is a table row, not a sentence
#                 (measured on the 13 samples with tables: sentences 0-47% table words, table rows 67-100%)


def _words(text):
    return re.findall(r"\w+", text.lower())


def key_sentences(text, n=3, table_words=frozenset()):
    """The n sentences that best stand for the text (they share its most frequent words). Table rows are left out:
    table_words, the words of every table cell (see summarize)."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?।。])\s+|\n", text) if len(s.split()) >= 6]
    def table_row(sentence):
        ws = _words(sentence)
        return sum(w in table_words for w in ws) >= TABLE_ROW * max(1, len(ws))
    sentences = [s for s in sentences if not table_row(s)]
    if not sentences:
        return []
    words = [w for w in re.findall(r"\w+", text.lower()) if w not in STOP and len(w) > 2 and not w.isdigit()]
    freq = Counter(words)

    def score(s):
        ws = [w for w in re.findall(r"\w+", s.lower()) if w in freq]
        return sum(freq[w] for w in ws) / (len(ws) + 5)
    best = sorted(sorted(range(len(sentences)), key=lambda i: -score(sentences[i]))[:n])
    seen, out = set(), []
    for i in best:  # skip near-duplicates (repeated paragraphs)
        if sentences[i] not in seen:
            seen.add(sentences[i])
            out.append(sentences[i])
    return out


def summarize(results, filename):
    """results = list of page results from pipeline.process_page."""
    full = "\n".join(r["final_text"] for r in results)
    # a header repeated on every page (left out of the page text) usually names the document: it goes first, once
    top = next((t for r in results if (t := [x["text"] for x in r.get("running", []) if x["where"] == "top"])), [])
    head = "\n".join(top + [full])
    doc_type, _ = guess_type(head)
    types = Counter(r["type"] for r in results)
    langs = Counter(c for r in results for c in r["languages"])
    # the first line with words, without stray marks at its ends (a speck read as ".", a "/" before a line break)
    title = next((t for ln in head.splitlines()
                  if len(t := ln.strip().lstrip(EDGE_MARKS + ".").rstrip(EDGE_MARKS)) > 3), "")
    overview = [
        f"{len(results)} page(s): " + ", ".join(f"{n} {t}" for t, n in types.most_common()),
        "Language(s): " + (", ".join(lang_name(c) for c in langs) if langs else "not detected"),
        f"{sum(len(r['tables']) for r in results)} table(s), "
        f"{sum(bool(r['ocr']) for r in results)} page(s) read with OCR, "
        f"{sum(bool(r['flags']) and r['type'] != 'blank' for r in results)} page(s) need a human check",
    ]
    return {"file": filename, "doc_type": doc_type, "title": title[:100], "overview": overview,
            "facts": key_facts(results), "fields": fields.extract(results, doc_type),
            "personal_data": personal_data(full),
            "key_sentences": key_sentences(full, table_words=frozenset(
                w for r in results for t in r["tables"] for row in t["rows"] for cell in row for w in _words(cell or "")))}


def for_ai(results):
    """The document text, page by page, in the form the AI summary (local_ai.summarize) expects."""
    return "\n\n".join(f"=== Page {r['page']} ===\n{r['final_text']}" for r in results)
