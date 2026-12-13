"""
fields.py - the main fields of a document, found on this computer (free, instant, nothing sent anywhere).

  invoice / receipt / order   number, date, due date, buyer, subtotal, tax, total, currency, GSTIN
  bank statement              period, account number (hidden), opening and closing balance
  lorry receipt / bilty       G.R. / bilty no., date, from, to, consignor, consignee, GSTINs, packages,
                              description, weight, declared value, freight (paid / to pay / TBB), e-way bill
                              no., private marka, delivery at
  ID (KYC) form               name, date of birth, Aadhaar and PAN (hidden, all but the last 4, as the masked copy
                              shows them), date

How: every field has the labels that real forms print before it (English, Hindi, Chinese) and the kind of
value that must follow it (a date, an amount, a GSTIN ...). The value is taken from the same line after the
label (up to the next label), or from the next line when the label stands alone. A row of labels followed by a
row with as many parts is read as columns. On a scan or photo, the value can also be the piece of text beside or
below the label. A value that does not look right for its kind is not used: a field that is not found is left
out, never guessed. When a field is found in more than one place, a value OCR read surely beats one it was unsure
of (below UNSURE: a smudge or a scrap of a line can be read as letters), and then the nearest place wins.

Checks, where a document allows one:
  * GSTIN   its last character is a check digit (the official GST formula), so a misread character is caught;
            a character OCR often confuses (O/0, I/1, S/5, B/8, Z/2) is corrected only when the check digit
            then matches. The first two digits name the state.
  * totals  subtotal + taxes = total
  * bank    opening balance + deposits - withdrawals = closing balance

    python src/fields.py samples/sample_04.pdf      the fields of one document
    python src/fields.py --score                     how many fields are right on the samples (answer key:
                                                     samples/truth/fields.json)
    python src/fields.py --score FOLDER KEY.json     the same for your own documents and answer key
    (the app shows them in the Summary tab; batch.py saves one row per document in output/batch/fields.csv)
"""

import itertools
import json
import re
import sys
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import mask

# ---------------------------------------------------------------- values

MONTHS = "jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec"
DATE = re.compile(rf"(?<!\d)(\d{{1,2}})\s?[-/.]\s?(\d{{1,2}})\s?[-/.]\s?(\d{{4}}|\d{{2}})(?!\d)|"
                  rf"(?<!\d)(\d{{4}})-(\d{{1,2}})-(\d{{1,2}})(?!\d)|"
                  rf"(?<!\d)(\d{{1,2}})\s(?:{MONTHS})[a-z]*\.?,?\s(\d{{4}})", re.I)
AMOUNT = re.compile(r"(?<![\w.,])(\d[\d.,]*\d|\d)(?!\d|[.,]\d|\s?%)")  # not "2" of "2.5%"
TOKEN = re.compile(r"(?<![\w/-])[A-Za-z0-9]+(?:[/.-][A-Za-z0-9]+)*")
EWAY = re.compile(r"(?<!\d)(\d{4})\s?(\d{4})\s?(\d{4})(?!\d)")
LETTERS = re.compile(r"[^\W\d_]")
EDGES = " \t:;|-–—.,=_*#·•\"'()"

GST_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
GSTIN_SHAPE = re.compile(r"\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]")
STATES = {  # GST state codes (first two digits of a GSTIN)
    "01": "Jammu & Kashmir", "02": "Himachal Pradesh", "03": "Punjab", "04": "Chandigarh", "05": "Uttarakhand",
    "06": "Haryana", "07": "Delhi", "08": "Rajasthan", "09": "Uttar Pradesh", "10": "Bihar", "11": "Sikkim",
    "12": "Arunachal Pradesh", "13": "Nagaland", "14": "Manipur", "15": "Mizoram", "16": "Tripura",
    "17": "Meghalaya", "18": "Assam", "19": "West Bengal", "20": "Jharkhand", "21": "Odisha",
    "22": "Chhattisgarh", "23": "Madhya Pradesh", "24": "Gujarat", "26": "Dadra & Nagar Haveli and Daman & Diu",
    "27": "Maharashtra", "29": "Karnataka", "30": "Goa", "31": "Lakshadweep", "32": "Kerala",
    "33": "Tamil Nadu", "34": "Puducherry", "35": "Andaman & Nicobar", "36": "Telangana", "37": "Andhra Pradesh",
    "38": "Ladakh", "97": "Other territory", "99": "Centre jurisdiction"}
AS_DIGIT = {"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "S": "5", "B": "8", "Z": "2", "G": "6"}
AS_LETTER = {v: k for k, v in AS_DIGIT.items() if k not in "DQL"}
DIGIT_AT = set(range(0, 2)) | set(range(7, 11))
LETTER_AT = set(range(2, 7)) | {11}


def gstin_ok(g):
    """The official GSTIN check digit: weights 1,2,1,2...; each product adds (product // 36 + product % 36)."""
    total = 0
    for i, ch in enumerate(g[:14]):
        v = GST_CHARS.index(ch) * (2 if i % 2 else 1)
        total += v // 36 + v % 36
    return GST_CHARS[(36 - total % 36) % 36] == g[14]


def read_gstin(token):
    """(gstin, fixed) for a 15-character token, or None. A digit/letter that OCR often confuses is corrected
    only where the position demands the other kind and the check digit then matches."""
    if GSTIN_SHAPE.fullmatch(token) and gstin_ok(token):
        return token, False
    fixed = "".join(AS_DIGIT.get(c, c) if i in DIGIT_AT else AS_LETTER.get(c, c) if i in LETTER_AT else c
                    for i, c in enumerate(token))
    fixed = fixed[:13] + ("Z" if fixed[13] == "2" else fixed[13]) + fixed[14:]  # the 14th character is always Z
    # the 13th and 15th characters may be a digit or a letter: try both readings of a confusable one
    options = [[c, AS_DIGIT.get(c, c), AS_LETTER.get(c, c)] if i in (12, 14) else [c] for i, c in enumerate(fixed)]
    good = {g for g in ("".join(p) for p in itertools.product(*options))
            if GSTIN_SHAPE.fullmatch(g) and gstin_ok(g)}
    if len(good) == 1:  # exactly one reading passes the check digit
        return good.pop(), True
    return (token, False) if GSTIN_SHAPE.fullmatch(token) else None


def find_gstins(line):
    """GSTINs in a line: (start, gstin, fixed)."""
    up = re.sub(r"(?i)gstin|gst\s*no|unique\s*id|(?:transporter|transport|trans)\s*id", lambda m: " " * len(m[0]),
                line).upper()
    out = []
    for m in re.finditer(r"(?<![0-9A-Z])[0-9A-Z]{15}(?![0-9A-Z])", up):
        got = read_gstin(m[0])
        if got:
            out.append((m.start(), *got))
    return out


def amount_of(token):
    """'11.250.00' or '1,00,000.50' -> float. The last separator is the decimal point only if 1-2 digits follow."""
    m = re.fullmatch(r"(.*?)[.,](\d{1,2})", token)
    whole, cents = (m[1], m[2]) if m else (token, "0")
    whole = re.sub(r"[.,]", "", whole)
    return float(f"{whole or 0}.{cents}") if whole.isdigit() or not whole else None


def _no_dates(text):
    return DATE.sub(" ", text)


ID_LABEL = {"aadhaar": "Aadhaar", "pan": "PAN"}   # kind -> the word the masking step looks for next to the number


def value_of(kind, text, cut=False):
    """The value of `kind` at the start of `text` (what follows a label), or None. cut: the text comes from OCR,
    where two spaces separate pieces of text read apart: the value is the first piece."""
    text = text.strip(EDGES)
    if cut:
        text = re.split(r"\s{2,}", text)[0].strip(EDGES)
    if not text:
        return None
    if kind == "date":
        for m in DATE.finditer(text):
            d, mo = (m[1], m[2]) if m[1] else (m[6], m[5]) if m[4] else (m[7], "1")
            if 1 <= int(d) <= 31 and 1 <= int(mo) <= 12:
                return re.sub(r"\s+(?=[-/.])|(?<=[-/.])\s+", "", m[0])
        return None
    if kind == "money":  # the last amount: "Total (3 items)  1,250.00"
        found = [t for t in AMOUNT.findall(_no_dates(text))
                 if amount_of(t) is not None and not re.fullmatch(r"\d{9,}", t)]  # 9+ bare digits: a phone no.
        return found[-1] if found else None
    if kind == "count":  # a number of packages: a whole number, at most 5 digits
        m = AMOUNT.search(_no_dates(text))
        return m[1] if m and re.fullmatch(r"\d{1,5}", m[1]) else None
    if kind == "weight":
        m = AMOUNT.search(_no_dates(text))
        return m[1] if m and amount_of(m[1]) is not None and len(re.sub(r"\D", "", m[1])) <= 7 else None
    if kind == "id":  # the first word with a digit in it
        return next((t for m in TOKEN.finditer(_no_dates(text))
                     if len(t := m[0].strip(".-/")) >= 2 and any(c.isdigit() for c in t)), None)
    if kind == "eway":
        m = EWAY.search(text)
        return "".join(m.groups()) if m else None
    if kind == "status":
        return None
    if kind in ID_LABEL:   # an ID number after its label, as the masking step recognises it (the label is what
        said = ID_LABEL[kind]   # tells it the number is an Aadhaar number or a PAN); extract() shows it hidden
        found = [f for f in mask.find(f"{said}: {text}") if f["kind"].startswith(said)]
        return found[0]["value"] if found else None
    if kind == "sentence":
        text = re.split(r"(?<=\w)[.。]\s", text)[0]
    # text: a name or a place (a GSTIN in it is a field of its own)
    text = re.sub(r"(?<![0-9A-Z])\d{2}[0-9A-Z]{13}(?![0-9A-Z])|\d{8,}", " ", text)  # and no phone numbers
    text = re.sub(r"\.{3,}|_{3,}", " ", text).strip(EDGES)
    text = re.sub(r"\s{2,}", "  ", text)
    if len(LETTERS.findall(text)) < 2:
        return None
    return mask.mask_text(text)[0][:80]


# ---------------------------------------------------------------- labels

def _labels(*patterns):
    return [re.compile(rf"(?<![A-Za-z0-9ऀ-ॿ]){p}(?![A-Za-zऀ-ॿ])", re.I) for p in patterns]


NO = r"\s*(?:no|number|nr|#|नंबर|नं)(?![A-Za-z])\.?"  # (no \b: Python sees no word edge after "ं")
F = {  # field name -> (kind, labels in order of preference)
    "Number": ("id", _labels(rf"invoice{NO}", rf"bill{NO}", r"bill(?=\s*:)", rf"receipt{NO}", rf"order{NO}",
                             rf"challan{NO}", r"发票号码?", r"发票编号")),
    "G.R. / bilty number": ("id", _labels(rf"g\.?\s?r\.?{NO}", rf"l\.?\s?r\.?{NO}", rf"c\.?\s?n\.?{NO}",
                                          rf"bilty{NO}", rf"bilti{NO}", rf"बिल्टी{NO}", rf"consignment\s*note{NO}",
                                          rf"docket{NO}", r"क्रं?\.", r"क्रमांक")),
    "Date": ("date", _labels(r"invoice\s*date", r"bill\s*date", r"date", r"dated", r"दिनांक", r"तारीख", r"日期")),
    "Due date": ("date", _labels(r"due\s*date", r"payment\s*due", r"due")),
    "Buyer": ("text", _labels(r"bill(?:ed)?\s*to", r"sold\s*to", r"buyer", r"customer", r"买方", r"क्रेता")),
    "Subtotal": ("money", _labels(r"sub[\s-]*tot(?:al)?\b\.?", r"taxable\s*(?:value|amount)")),
    "Total": ("money", _labels(r"grand\s*total", r"g\.\s?total", r"net\s*payable", r"amount\s*due",
                               r"total\s*amount", r"net\s*amount", r"total", r"कुल\s*योग", r"कुल", r"टोटल", r"合计")),
    "Payment": ("sentence", _labels(r"payment\s*(?:by|mode|terms)", r"付款方式")),
    "Period": ("text", []),
    "Opening balance": ("money", _labels(r"opening\s*balance", r"balance\s*b/?f", r"brought\s*forward")),
    "Closing balance": ("money", _labels(r"closing\s*balance", r"balance\s*c/?f", r"carried\s*forward")),
    "From": ("text", _labels(r"from", r"booking\s*(?:from|station|office)")),
    "To": ("text", _labels(r"to", r"destination", r"delivery\s*station")),
    "Consignor": ("text", _labels(r"consignor", r"consigner", r"sender", r"shipper",
                                  r"भेजने\s*वाला(?:\s*मैसर्स)?", r"प्रेषक")),
    "Consignee": ("text", _labels(r"consignee", r"receiver", r"पाने\s*वाला(?:\s*मैसर्स)?", r"प्राप्तकर्ता")),
    "Packages": ("count", _labels(r"no\.?\s*of\s*(?:pkgs?|packages|articles|bags)\.?", r"pkgs?\.?", r"packages",
                                  r"nags?", r"नग", r"articles")),
    "Description": ("text", _labels(r"description(?:\s*\(?\s*said\s*to\s*contain\s*\)?)?", r"said\s*to\s*contain",
                                    r"नाम\s*वस्तु", r"विवरण", r"goods")),
    "Weight (kg)": ("weight", _labels(r"charged\s*weight(?:\s*kg\.?)?", r"sender'?s\s*weight(?:\s*kg\.?)?",
                                      r"gr\.?\s*wt\.?(?:\s*\(?kg\)?)?", r"actual\s*weight", r"weight(?:\s*kg\.?)?",
                                      r"वजन")),
    "Declared value": ("money", _labels(r"invoice\s*value", r"declared\s*value", r"d\.\s?value", r"value",
                                        r"मूल्य")),
    "Freight": ("money", _labels(r"freight(?:\s*rs\.?)?", r"कुल\s*किराया", r"किराया")),
    "E-way bill no.": ("eway", _labels(r"e[\s-]?way\s*(?:bill)?(?:\s*no\.?)?", r"ewb\s*n?o?\.?", r"ewbn")),
    "Private marka": ("id", _labels(r"private\s*marka?", r"p\.\s?m\.", r"प्राइवेट\s*मार्का", r"मार्का")),
    "Delivery at": ("text", _labels(r"delivery\s*at", r"deliver\s*at")),
    # identity (KYC) forms; an ID number is shown hidden, the way the masking step hides it (all but its last 4)
    # (no bare Hindi "नाम": it is also part of "पिता का नाम" (father's name), "बैंक का नाम", "नाम वस्तु")
    "Name": ("text", _labels(r"(?:full|applicant'?s?|customer'?s?|account\s*holder'?s?)\s*name",
                             r"name\s*of\s*(?:the\s*)?(?:applicant|customer|account\s*holder)", r"name",
                             r"पूरा\s*नाम", r"आवेदक\s*का\s*नाम")),
    "Date of birth": ("date", _labels(r"date\s*of\s*birth", r"d\.?\s?o\.?\s?b\.?", r"जन्म\s*(?:तिथि|तारीख)")),
    "Aadhaar": ("aadhaar", _labels(r"aadhaa?r(?:\s*(?:card\s*)?(?:no\.?|number))?", r"आधार(?:\s*(?:संख्या|नंबर))?")),
    "PAN": ("pan", _labels(r"pan(?:\s*(?:card\s*)?(?:no\.?|number))?", r"पैन(?:\s*(?:संख्या|नंबर))?")),
    # labels read only so that their words are not taken for another field ("Date of birth" is not a date field)
    "_ignore": ("text", _labels(r"date\s*of\s*birth", r"d\.?o\.?b\.?", r"rate", r"amount",
                                r"freight\s*to\s*pay", r"to\s*pay", r"particulars", r"remarks", r"booking\s*incharge", r"(?:consignor|consignee|driver|office|transporter)\s*copy",
                                r"gstin", r"gst\s*no", r"pan(?=\s*[:.])", r"mob(?:ile)?\.?", r"ph(?:one)?\.?(?=\s*[:.])",
                                r"add(?:ress)?(?=\s*[:.])", r"e-?mail",
                                r"(?:bank|branch|father'?s?|mother'?s?|spouse'?s?|husband'?s?|nominee'?s?|company|firm)"
                                r"\s*name",   # not the person's own name (KYC forms)
                                r"name\s*of\s*(?:the\s*)?(?:bank|branch|father|mother|spouse|husband|nominee|guardian|"
                                r"company|firm|employer)",
                                r"transporter\s*id", r"transport\s*id", r"trans\s*id", r"gst\s*payable\s*by")),
}
TEXT_NEEDS_COLON = {"Buyer", "Consignor", "Consignee", "From", "To", "Description", "Delivery at", "Payment", "Name"}

INVOICE = ["Number", "Date", "Due date", "Buyer", "Subtotal", "Total", "Payment"]
FIELDS_FOR = {
    "Invoice": INVOICE, "Receipt": INVOICE, "Order": INVOICE, "Delivery note": INVOICE,
    "Bank statement": ["Opening balance", "Closing balance"],
    "KYC / identity form": ["Name", "Date of birth", "Aadhaar", "PAN", "Date"],
    "Lorry receipt / bilty": ["G.R. / bilty number", "Date", "From", "To", "Consignor", "Consignee", "Packages",
                              "Description", "Weight (kg)", "Declared value", "Freight", "Total", "E-way bill no.",
                              "Private marka", "Delivery at"],
}
TAX = re.compile(r"(?i)(?<![a-z])(?:[csiu]gst|gst|vat|tax|cess)(?![a-z])(?!\s*invoice)|税")
CURRENCY = {"INR": r"\bINR\b|₹|\bRs\.?(?=\s?\d)|रुपये", "USD": r"\bUSD\b|US\$", "EUR": r"\bEUR\b|€",
            "CNY": r"\bCNY\b|\bRMB\b|人民币", "GBP": r"\bGBP\b|£"}
FREIGHT_STATUS = [("Paid", r"(?<![a-z])paid(?![a-z])"), ("To pay", r"(?<![a-z])to\s*pay(?![a-z])"),
                  ("To be billed (TBB)", r"(?<![a-z])(?:t\.?b\.?b\.?|to\s*be\s*billed)(?![a-z])")]


def _matches(line, names):
    """All label matches in a line, longest first where they overlap: [(start, end, field, preference)]."""
    found = []
    for name in names + ["_ignore"]:
        for pref, rx in enumerate(F[name][1]):
            found += [(m.start(), m.end(), name, pref) for m in rx.finditer(line)]
    found.sort(key=lambda f: (f[0], -(f[1] - f[0])))
    kept, end = [], -1
    for f in found:
        if f[0] >= end:
            kept.append(f)
            end = f[1]
    return kept


def _starts_part(line, start, end):
    """A label of a name/place counts only at the start of a line or a part of it, or before a colon:
    'Consignee: X' yes, 'GST payable by consignor or consignee' no."""
    before = line[:start]
    return (not before.strip() or re.search(r"(\s{2,}|\||:)\s*$", before)
            or re.match(r"\s*[:;：]", line[end:]))


def _lines(results):
    """(page, line, from_ocr) for every line of text, then every table row (cells joined with ' | ')."""
    for r in results:
        for ln in r["final_text"].splitlines():
            if ln.strip():
                yield r["page"], ln, bool(r.get("ocr"))
        for t in r.get("tables", []):
            for row in t["rows"]:
                if any(c for c in row):
                    yield r["page"], " | ".join(c or "" for c in row), t.get("from") == "scan"


def _candidates(lines, names):
    """field -> [(preference, order, value, page)] from label/value pairs."""
    cand = {}
    for i, (page, line, ocr) in enumerate(lines):
        labels = [m for m in _matches(line, names)
                  if not (m[2] in TEXT_NEEDS_COLON and not _starts_part(line, m[0], m[1]))]
        if not labels:
            continue
        parts = [line[m[1]:(labels[k + 1][0] if k + 1 < len(labels) else len(line))] for k, m in enumerate(labels)]
        nxt = lines[i + 1][1] if i + 1 < len(lines) and lines[i + 1][0] == page else ""
        nxt_labels = _matches(nxt, names)
        nxt_free = nxt[:nxt_labels[0][0]] if nxt_labels else nxt
        empty = [k for k, p in enumerate(parts) if not p.strip(EDGES)]
        real = [m for m in labels if m[2] != "_ignore"]
        columns = re.split(r"\s{2,}|\s*\|\s*", nxt_free.strip()) if nxt_free.strip() else []
        as_columns = len(real) >= 2 and len(empty) == len(labels) and len(columns) == len(labels)
        for k, (start, end, name, pref) in enumerate(labels):
            if name == "_ignore":
                continue
            kind = F[name][0]
            if as_columns:  # a row of labels, then a row with one part per label
                value = value_of(kind, columns[k], ocr)
            elif k in empty and len(empty) == 1 and len(labels) == 1:  # a label alone: the value is below it
                value = value_of(kind, nxt_free, ocr)
            else:
                value = value_of(kind, parts[k], ocr)
            if value:
                cand.setdefault(name, []).append((3, pref, i, value, page))
    return cand


UNSURE = 80  # an OCR piece read with less confidence than this (%) is marked "look at it": often handwriting


def _boxes(r, with_conf=False):
    """The OCR pieces of text of a page with their positions: [(text, (x0, y0, x1, y1))] (+ confidence)."""
    return [(ln["text"], tuple(ln["box"])) + ((ln.get("conf"),) if with_conf else ())
            for ln in ((r.get("ocr") or {}).get("lines") or [])
            if ln["text"].strip() and ln["box"][2] > ln["box"][0] and ln["box"][3] > ln["box"][1]]


def _typical_height(boxes):
    hs = sorted(b[3] - b[1] for _, b in boxes)
    return hs[len(hs) // 2]


def _row_overlap(a, b):
    return min(a[3], b[3]) - max(a[1], b[1])


def _gap_x(a, x0, x1):
    """Horizontal gap between box a and the span x0..x1 (0 when they overlap)."""
    return max(0, a[0] - x1, x0 - a[2])


def _same_row(a, b):
    """Two pieces of text on one row (a photo may be a little slanted): their middles are close."""
    return abs((a[1] + a[3]) - (b[1] + b[3])) / 2 <= 0.6 * max(a[3] - a[1], b[3] - b[1])


def _right_of(boxes, i, h):
    """The nearest piece of text to the right of box i on its row (at most 6 text heights away), or None."""
    b = boxes[i][1]
    right = [j for j, o in enumerate(boxes) if j != i and _same_row(o[1], b) and b[2] - h / 2 <= o[1][0] <= b[2] + 6 * h]
    return min(right, key=lambda j: boxes[j][1][0]) if right else None


def _near(boxes, i, lx0, lx1, h, owned):
    """Where the value of a label (in box i, from x = lx0 to lx1) can be on a form: the next piece of text to its
    right on the same row, then the pieces just below it in the same column, nearest first. A piece that is the
    value to the right of another label (owned) is not taken from below."""
    b = boxes[i][1]
    right = _right_of(boxes, i, h)
    below = sorted((j for j, o in enumerate(boxes) if j != i and owned.get(j, i) == i
                    and b[3] - h / 2 <= o[1][1] <= b[3] + 3 * h and _gap_x(o[1], lx0, lx1) <= max(lx1 - lx0, 2 * h)),
                   key=lambda j: (int(max(0, boxes[j][1][1] - b[3]) // h), _gap_x(boxes[j][1], lx0, lx1)))
    return ([(1, boxes[right])] if right is not None else []) + [(2, boxes[j]) for j in below[:3]]


def _by_position(results, names, cand):
    """OCR pages, piece by piece: a label's value follows it in the same piece of text; if not, it is the piece to
    its right, or the piece below it (forms put values beside or under their labels)."""
    for r in results:
        boxes = _boxes(r)
        if not boxes:
            continue
        h = _typical_height(boxes)
        found = {i: [m for m in _matches(t, names) if not (m[2] in TEXT_NEEDS_COLON and not _starts_part(t, m[0], m[1]))]
                 for i, (t, _) in enumerate(boxes)}
        owned = {}  # piece -> the label piece it stands to the right of
        for i, labels in found.items():
            if labels and not boxes[i][0][labels[-1][1]:].strip(EDGES):
                j = _right_of(boxes, i, h)
                if j is not None and not found.get(j):
                    owned[j] = i
        for i, labels in found.items():
            text, b = boxes[i]
            for k, (start, end, name, pref) in enumerate(labels):
                if name == "_ignore":
                    continue
                kind = F[name][0]
                rest = text[end:labels[k + 1][0] if k + 1 < len(labels) else len(text)]
                value, where = value_of(kind, rest, cut=True), 0
                if not value and k == len(labels) - 1:
                    lx0 = b[0] + (b[2] - b[0]) * start / max(1, len(text))
                    lx1 = b[0] + (b[2] - b[0]) * end / max(1, len(text))
                    for where, (t, _) in _near(boxes, i, lx0, lx1, h, owned):
                        other = _matches(t, names)
                        value = value_of(kind, t[:other[0][0]] if other else t, cut=True)
                        if value:
                            break
                if value:
                    cand.setdefault(name, []).append((where, pref, i, value, r["page"]))


def _confidence(results, page, value):
    """How sure OCR was of the piece of text a value came from, or None (not from OCR). The piece that is exactly
    the value, else one that holds it as whole words; if several do, the surest."""
    want = re.sub(r"\s+", " ", value).strip().lower()
    pieces = [(re.sub(r"\s+", " ", t).strip(EDGES + " ").lower(), c) for r in results if r["page"] == page
              for t, _, c in _boxes(r, with_conf=True) if c is not None]
    exact = [c for t, c in pieces if t == want]
    inside = [c for t, c in pieces if re.search(rf"(?<!\w){re.escape(want)}(?!\w)", t)]
    found = exact or inside
    return max(found) if found else None


def _unsure(results, page, value):
    """OCR read the piece of text a value came from with less confidence than UNSURE (not from OCR: not unsure)."""
    conf = _confidence(results, page, value)
    return conf is not None and conf < UNSURE


def _table_columns(results, names, cand):
    """Tables whose header cell is a label: the first good value below it in that column."""
    for r in results:
        for t in r.get("tables", []):
            rows = t["rows"]
            if len(rows) < 2:
                continue
            for j, head in enumerate(rows[0]):
                labels = _matches(head or "", names)
                if len(labels) != 1 or labels[0][2] == "_ignore" or (head or "").strip(EDGES)[labels[0][1]:].strip():
                    continue
                name, pref = labels[0][2], labels[0][3]
                for row in rows[1:]:
                    value = value_of(F[name][0], row[j] or "") if j < len(row) else None
                    if value:
                        cand.setdefault(name, []).append((3, pref, 10 ** 6, value, r["page"]))
                        break


def _gstin_roles(lines, doc_type, results):
    issuer = "Transporter" if doc_type == "Lorry receipt / bilty" else "Seller" if doc_type in FIELDS_FOR else "Issuer"
    roles = [("consignor", r"consignor|consigner|sender|shipper|भेजने\s*वाला|seller|supplier"),
             ("consignee", r"consignee|receiver|पाने\s*वाला|buyer|bill(?:ed)?\s*to|customer|买方"),
             ("transporter", r"transporter|transport\s*id|trans\s*id")]

    def role_in(text):
        """The last role label in a piece of text: before a colon, or starting a short line."""
        short = len(text.split()) <= 8
        hits = [(m.end(), who) for who, rx in roles for m in re.finditer(rf"(?i)(?:{rx})", text)
                if re.match(r"\s*[:;：]", text[m.end():]) or (short and not text[:m.start()].strip())]
        return max(hits)[1] if hits else None

    placed = {}  # OCR pages: GSTIN -> the role label nearest above it in its column, or before it on its row
    for r in results:
        boxes = _boxes(r)
        if not boxes:
            continue
        h = _typical_height(boxes)
        labels = [(who, b) for text, b in boxes for who, rx in roles for m in re.finditer(rf"(?i)(?:{rx})", text)
                  if not text[:m.start()].strip() or re.match(r"\s*[:;：]", text[m.end():])]
        for text, b in boxes:
            for start, g, _ in find_gstins(text):
                if role_in(text[:start]):
                    placed[g] = role_in(text[:start])
                    continue
                near = [(max(0, b[1] - lb[3]) + (0 if _gap_x(lb, b[0], b[2]) <= 2 * h else 2 * h), who)
                        for who, lb in labels if lb != b and lb[1] <= b[1] + h / 2 and b[1] - lb[3] <= 6 * h
                        and (_gap_x(lb, b[0], b[2]) <= 2 * h or (_row_overlap(lb, b) > 0 and lb[2] <= b[0] + h))]
                if near:
                    placed[g] = min(near)[1]

    out, seen, first, letterhead = [], set(), {}, False
    for i, (page, line, _) in enumerate(lines):
        first.setdefault(page, i)
        for start, g, fixed in find_gstins(line):
            if g in seen:
                continue
            seen.add(g)
            role = placed.get(g) or role_in(line[:start])
            for j in range(i - 1, max(first[page] - 1, i - 4), -1):
                if role:
                    break
                role = role_in(lines[j][1])
            if role is None and i - first[page] < 6 and not letterhead:  # only the first GSTIN at the top
                role = issuer.lower() + " (letterhead)"
                letterhead = True
            ok = gstin_ok(g)
            note = (STATES.get(g[:2], "unknown state code") + ("; check digit OK" if ok else
                    "; check digit does NOT match: a character may be misread, or it is not a real GSTIN")
                    + ("; misread characters corrected (check digit confirms)" if fixed else ""))
            out.append({"field": f"GSTIN of {role}" if role else "GSTIN (whose: unclear)", "value": g, "page": page,
                        "check": ok, "note": note})
    return out


def _period(text):
    m = re.search(rf"({DATE.pattern})\s*(?:to|-|–|till|until)\s*({DATE.pattern})", text, re.I)
    return f"{value_of('date', m[1])} to {value_of('date', m[10])}" if m else None


def _bank_check(results, opening, closing):
    """Opening + deposits - withdrawals = closing, from the statement's table columns."""
    dep = wd = 0.0
    used = False
    for r in results:
        for t in r.get("tables", []):
            head = [(c or "").lower() for c in t["rows"][0]] if t["rows"] else []
            cols = {k: next((j for j, h in enumerate(head) if re.search(rx, h)), None)
                    for k, rx in (("dep", r"deposit|credit|\bcr\b"), ("wd", r"withdrawal|debit|\bdr\b"))}
            if cols["dep"] is None or cols["wd"] is None:
                continue
            used = True
            for row in t["rows"][1:]:
                for k, j in cols.items():
                    cell = (row[j] or "").strip() if j < len(row) else ""
                    if cell and (v := amount_of(cell.replace(" ", ""))) is not None:
                        dep, wd = (dep + v, wd) if k == "dep" else (dep, wd + v)
    if not used:
        return None
    return abs(amount_of(opening) + dep - wd - amount_of(closing)) < 0.015, dep, wd


def extract(results, doc_type):
    """The main fields of a processed document: [{'field', 'value', 'page', 'check', 'note'}].
    check is True (a check passed), False (a check failed: look at it) or None (nothing to check against)."""
    names = FIELDS_FOR.get(doc_type, ["Date"])
    lines = list(_lines(results))
    text = "\n".join(ln for _, ln, _ in lines)
    text_lines = [ln for r in results for ln in r["final_text"].splitlines() if ln.strip()]
    table_rows = [ln for _, ln, _ in lines if " | " in ln and ln not in text_lines]
    cand = _candidates(lines, names)
    _by_position(results, names, cand)
    _table_columns(results, names, cand)
    # of the places a field was found: a value OCR read surely before one it was unsure of (a scrap read at 30% to the
    # right of a "Sender's" label must not beat the printed name under "CONSIGNOR:"), then the nearest place (in the
    # label's own piece, to its right, below it, the text lines), the label's preference, the order on the page
    best = {n: min(c, key=lambda v: (_unsure(results, v[4], v[3]), v)) for n, c in cand.items() if n in names}
    out = []
    for name in names:
        if name in best:
            _, pref, _, value, page = best[name]
            conf = _confidence(results, page, value)
            unsure = conf is not None and conf < UNSURE
            # a page the local AI re-read: on the handwritten bilties both Qwen3-VL sizes wrote names that are not
            # on the paper, so its readings are never taken as sure
            by_ai = any(r["page"] == page and (r.get("ocr") or {}).get("ai_read") for r in results)
            note = (f"OCR was unsure ({conf:.0f}%), often handwriting: check it" if unsure else
                    "read by the local AI, which can guess unclear writing: check it" if by_ai else "")
            if F[name][0] in ID_LABEL:  # an ID number is shown hidden, the way the masking step hides it
                value = mask.hidden(value)
            out.append({"field": name, "value": value, "page": page, "check": False if note else None, "note": note})
    got = {f["field"]: f for f in out}
    if doc_type in FIELDS_FOR and "Date" in names and "Date" not in got:  # receipts often print the date bare
        for page, line, _ in lines:
            if (d := value_of("date", line)) and not re.search(r"(?i)birth|d\.?o\.?b", line):
                got["Date"] = {"field": "Date", "value": d, "page": page, "check": None,
                               "note": "no label: the first date on the document"}
                out.insert(names.index("Date") if names.index("Date") <= len(out) else len(out), got["Date"])
                break

    if doc_type in ("Invoice", "Receipt", "Order", "Delivery note"):
        taxes = []
        for source in (text_lines, table_rows):
            for line in dict.fromkeys(source):  # the same line twice is one tax, two lines with equal amounts are two
                if TAX.search(line) and not re.search(r"(?i)gstin|tax\s*invoice", line):
                    v = value_of("money", TAX.split(line, maxsplit=1)[-1])
                    if v:
                        taxes.append(v)
            if taxes:
                break
        if taxes:
            tax_sum = sum(amount_of(t) for t in taxes)
            at = next((k for k, f in enumerate(out) if f["field"] == "Total"), len(out))
            out.insert(at, {"field": "Tax", "value": " + ".join(taxes), "page": None, "check": None,
                            "note": f"= {tax_sum:,.2f}" if len(taxes) > 1 else ""})
            if "Subtotal" in got and "Total" in got:
                ok = abs(amount_of(got["Subtotal"]["value"]) + tax_sum - amount_of(got["Total"]["value"])) < 1.0
                got["Total"]["check"] = ok
                got["Total"]["note"] = ("subtotal + tax = total" if ok else
                                        "subtotal + tax does NOT equal the total: one of them may be misread")
        cur = [c for c, rx in CURRENCY.items() if re.search(rx, text)]
        if cur:
            out.append({"field": "Currency", "value": " / ".join(cur), "page": None, "check": None, "note": ""})

    if doc_type == "Bank statement":
        period = _period(text)
        if period:
            out.insert(0, {"field": "Period", "value": period, "page": None, "check": None, "note": ""})
        accounts = [f for f in mask.find(text) if f["kind"] == "Bank account number"]
        if accounts:
            out.insert(1, {"field": "Account number", "value": mask.hidden(accounts[0]["value"]), "page": None,
                           "check": None, "note": "hidden: only the last digits are shown"})
        if "Opening balance" in got and "Closing balance" in got:
            res = _bank_check(results, got["Opening balance"]["value"], got["Closing balance"]["value"])
            if res:
                ok, dep, wd = res
                got["Closing balance"]["check"] = ok
                got["Closing balance"]["note"] = (
                    f"opening + deposits ({dep:,.2f}) - withdrawals ({wd:,.2f}) "
                    + ("= closing balance" if ok else "does NOT equal the closing balance: a row may be misread"))

    if doc_type == "Lorry receipt / bilty":
        low = text.lower()
        seen = [(name, len(re.findall(rx, low))) for name, rx in FREIGHT_STATUS]
        seen = [(n, c) for n, c in seen if c]
        if seen:
            status = seen[0][0]
            others = [n for n, _ in seen[1:]]
            note = (f"the word '{status.split(' (')[0].upper()}' is on the form"
                    + (f"; the form also prints {', '.join(others)}: check which one is marked" if others else ""))
            at = next((k for k, f in enumerate(out) if f["field"] == "Freight"), len(out))
            out.insert(at, {"field": "Freight status", "value": status, "page": None, "check": None, "note": note})

    out += _gstin_roles(lines, doc_type, results)
    return out


def as_row(found):
    """The fields of one document as one table row: {field: value}, plus 'Needs a look' naming failed checks."""
    row = {}
    for f in found:
        row.setdefault(f["field"], f["value"])
    bad = [f"{f['field']} ({f['note']})" for f in found if f["check"] is False]
    row["Needs a look"] = "; ".join(bad)
    return row


def _process(path):
    import pipeline as P
    doc = P.open_document(Path(path).read_bytes(), Path(path).name)
    results = P.process_pages(list(doc), "Auto", "auto", workers=P.READ_WORKERS)
    P.drop_running_lines(results)
    return results


def _squash(s):
    """Letters and digits only, in capitals (Hindi vowel signs kept): how two values are compared."""
    return "".join(ch for ch in s.upper() if ch.isalnum() or unicodedata.category(ch).startswith("M"))


def score(folder, key_path, results_for=None, show=print):
    """Compare the fields found in each file of `folder` with an answer key {file: {field: value}}. A value is
    right when it is the same apart from spaces, punctuation and capitals; close when it is a letter or two off.
    Answer-key values marked '(unsure)' (handwriting the key's author could not read for sure) are not scored.
    results_for(name): results already read (evaluate.py), instead of reading the file again."""
    from summary import summarize
    key = json.loads(Path(key_path).read_text(encoding="utf-8"))
    counts = Counter()
    for name, want in key.items():
        if name.startswith("_"):
            continue
        results = results_for(name) if results_for else _process(Path(folder) / name)
        found = summarize(results, name)["fields"]
        got = {}
        for f in found:
            got.setdefault(f["field"].replace(" (letterhead)", ""), f["value"])
        for field, value in want.items():
            if "(unsure)" in value:
                counts["unsure"] += 1
                continue
            g = got.get(field)
            verdict = ("missing" if g is None else "right" if _squash(g) == _squash(value) else
                       "close" if SequenceMatcher(None, _squash(g), _squash(value)).ratio() >= 0.85 else "wrong")
            counts[verdict] += 1
            if verdict != "right":
                show(f"  {verdict:<8} {name}  {field}: found {g!r}, answer key {value!r}")
    n = sum(counts[k] for k in ("right", "close", "wrong", "missing"))
    show(f"\n{counts['right']} of {n} fields right ({100 * counts['right'] / max(1, n):.0f}%), {counts['close']} close "
          f"(a letter or two off), {counts['wrong']} wrong, {counts['missing']} not found"
          + (f"; {counts['unsure']} unsure answer-key values not scored" if counts["unsure"] else ""))
    return counts


def main():
    args = sys.argv[1:]
    if args and args[0] == "--score":
        root = Path(__file__).resolve().parent.parent
        folder, key = (args[1], args[2]) if len(args) >= 3 else (root / "samples", root / "samples/truth/fields.json")
        score(folder, key)
        return
    from summary import summarize
    for path in args:
        s = summarize(_process(path), path)
        print(f"{path}: {s['doc_type']}")
        for f in s["fields"]:
            mark = {True: "OK ", False: "!! ", None: "   "}[f["check"]]
            print(f"  {mark}{f['field']:<26} {f['value']}" + (f"   ({f['note']})" if f["note"] else ""))


if __name__ == "__main__":
    main()
