"""
export.py - the results of a document as an Excel workbook or a Word document (made on this computer).

  Excel (.xlsx)  sheet "Summary": document type, overview and the main fields (fields.py) with their checks
                 sheet "Text": every line, with its page, where it came from (PDF text / OCR) and how sure OCR was
                 one sheet per table, numbers stored as numbers (so Excel can add them up)
                 sheet "Translation" when the document was translated
  Word (.docx)   the summary and main fields, then every page: its text and its tables as Word tables,
                 and the translation when there is one

Excel files are written with openpyxl (already installed with camelot). Word files are written directly: a .docx is
a zip of a few XML files (the Office Open XML standard), so no extra package is needed.

    python src/export.py samples/sample_04.pdf     ->  output/export/sample_04.xlsx and sample_04.docx
"""

import io
import re
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

from fields import amount_of

CHECK = {True: "✓ checked", False: "⚠ look at it", None: ""}
HEAD_FILL = "E8EEF4"
ILLEGAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")   # control characters Excel refuses


def _clean(text):
    """Text Excel accepts (no control characters)."""
    return ILLEGAL.sub("", str(text)) if text is not None else ""


def _cell_value(text):
    """A table cell as Excel should hold it: a plain number becomes a number (so it can be added up); anything else,
    and numbers with a leading zero (codes like 004127), stay text."""
    t = _clean(text).strip()
    if re.fullmatch(r"-?(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?", t) and not re.match(r"-?0\d", t):
        v = amount_of(t.lstrip("-"))
        if v is not None:
            return -v if t.startswith("-") else (int(v) if v.is_integer() and "." not in t else v)
    return t


def _sheet_name(name, used):
    name = re.sub(r"[\[\]:*?/\\]", " ", name)[:31]
    base, n = name, 2
    while name in used:
        name = f"{base[:28]} {n}"
        n += 1
    used.add(name)
    return name


def _header(ws, row):
    from openpyxl.styles import Font, PatternFill
    for c in ws[row]:
        c.font, c.fill = Font(bold=True), PatternFill("solid", fgColor=HEAD_FILL)


def _widths(ws, most=60):
    for col in ws.columns:
        longest = max((len(str(c.value)) for c in col if c.value is not None), default=8)
        ws.column_dimensions[col[0].column_letter].width = min(most, max(8, longest + 2))


def to_excel(results, summary, translations=None):
    """The workbook as bytes. summary = summary.summarize(...); translations = {page: translation} or None."""
    from openpyxl import Workbook   # loaded here: the rest of the app works without it
    from openpyxl.styles import Alignment, Font
    wb = Workbook()
    used = set()
    ws = wb.active
    ws.title = _sheet_name("Summary", used)
    ws.append(["File", _clean(summary["file"])])
    ws.append(["Looks like", _clean(summary["doc_type"])])
    if summary.get("title"):
        ws.append(["Title", _clean(summary["title"])])
    for line in summary["overview"]:
        ws.append(["", _clean(line)])
    if summary.get("personal_data"):
        ws.append(["Personal data", "Contains: " + ", ".join(summary["personal_data"]) + " (values not shown)"])
    ws.append([])
    ws.append(["Field", "Value", "Check", "Note", "Page"])
    _header(ws, ws.max_row)
    for f in summary.get("fields", []):
        ws.append([_clean(f["field"]), _clean(f["value"]), CHECK[f["check"]], _clean(f["note"]), f["page"] or ""])
    for c in ws["A"]:
        c.font = Font(bold=True)
    _widths(ws, most=70)

    ws = wb.create_sheet(_sheet_name("Text", used))
    ws.append(["Page", "Line", "Text", "Read from", "OCR sure (%)"])
    _header(ws, 1)
    for r in results:
        segs = r.get("segments") or [{"text": t} for t in r["final_text"].splitlines()]
        for n, s in enumerate(segs, 1):
            conf = s.get("conf")
            ws.append([r["page"], n, _clean(s["text"]), s.get("source", ""),
                       round(conf) if isinstance(conf, (int, float)) and s.get("source") != "PDF text" else ""])
    ws.column_dimensions["C"].width = 100
    for c in ws["C"]:
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"

    for r in results:
        for k, t in enumerate(r.get("tables", []), 1):
            ws = wb.create_sheet(_sheet_name(f"Table p{r['page']}" + (f"-{k}" if len(r["tables"]) > 1 else ""), used))
            for i, row in enumerate(t["rows"]):
                ws.append([_cell_value(c) for c in row])
                if i == 0:
                    _header(ws, 1)
            _widths(ws)

    if translations:
        ws = wb.create_sheet(_sheet_name("Translation", used))
        ws.append(["Page", "Translation"])
        _header(ws, 1)
        for page in sorted(translations):
            ws.append([page, _clean(translations[page].get("text", ""))])
        ws.column_dimensions["B"].width = 110
        for c in ws["B"]:
            c.alignment = Alignment(wrap_text=True, vertical="top")

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ---------------------------------------------------------------- Word

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
CONTENT_TYPES = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="xml" ContentType="application/xml"/>'
    '<Override PartName="/word/document.xml" '
    'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
    '<Override PartName="/word/styles.xml" '
    'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/></Types>')
RELS = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
        'officeDocument" Target="word/document.xml"/></Relationships>')
DOC_RELS = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
            'styles" Target="styles.xml"/></Relationships>')
BORDER = "".join(f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="999999"/>'
                 for s in ("top", "left", "bottom", "right", "insideH", "insideV"))
STYLES = (
    f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:styles {W}>'
    '<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="Calibri" '
    'w:cs="Calibri"/><w:sz w:val="22"/><w:szCs w:val="22"/></w:rPr></w:rPrDefault>'
    '<w:pPrDefault><w:pPr><w:spacing w:after="80" w:line="264" w:lineRule="auto"/></w:pPr></w:pPrDefault>'
    '</w:docDefaults>'
    '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>'
    '<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/>'
    '<w:pPr><w:spacing w:after="160"/></w:pPr><w:rPr><w:b/><w:sz w:val="36"/><w:szCs w:val="36"/></w:rPr></w:style>'
    '<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/>'
    '<w:next w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="280" w:after="100"/><w:outlineLvl w:val="0"/>'
    '</w:pPr><w:rPr><w:b/><w:sz w:val="28"/><w:szCs w:val="28"/></w:rPr></w:style>'
    '<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/>'
    '<w:next w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="200" w:after="80"/><w:outlineLvl w:val="1"/>'
    '</w:pPr><w:rPr><w:b/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr></w:style>'
    '<w:style w:type="table" w:styleId="TableGrid"><w:name w:val="Table Grid"/><w:tblPr>'
    f'<w:tblBorders>{BORDER}</w:tblBorders><w:tblCellMar><w:left w:w="80" w:type="dxa"/>'
    '<w:right w:w="80" w:type="dxa"/></w:tblCellMar></w:tblPr></w:style></w:styles>')
PAGE = ('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'  # A4
        '<w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134" w:header="567" w:footer="567" '
        'w:gutter="0"/></w:sectPr>')


def _run(text, bold=False):
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(text))
    return (f'<w:r>{"<w:rPr><w:b/></w:rPr>" if bold else ""}'
            f'<w:t xml:space="preserve">{escape(text)}</w:t></w:r>')


def _para(text="", style=None, bold=False):
    ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f"<w:p>{ppr}{_run(text, bold) if text else ''}</w:p>"


def _table(rows, header=True):
    width = max((len(r) for r in rows), default=0)
    if not width:
        return ""
    out = ['<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:w="0" w:type="auto"/></w:tblPr><w:tblGrid>',
           '<w:gridCol/>' * width, '</w:tblGrid>']
    for i, row in enumerate(rows):
        cells = list(row) + [""] * (width - len(row))
        out.append("<w:tr>" + "".join(
            f'<w:tc><w:tcPr><w:tcW w:w="0" w:type="auto"/></w:tcPr>{_para(c or "", bold=header and i == 0)}</w:tc>'
            for c in cells) + "</w:tr>")
    out.append("</w:tbl>")
    return "".join(out) + _para()  # Word wants a paragraph after a table


def to_word(results, summary, translations=None):
    """The Word document as bytes (same inputs as to_excel)."""
    body = [_para(summary["file"], "Title"), _para(f"Looks like: {summary['doc_type']}", bold=True)]
    body += [_para(line) for line in summary["overview"]]
    if summary.get("personal_data"):
        body.append(_para("Contains personal data: " + ", ".join(summary["personal_data"]) + " (values not shown)."))
    if summary.get("fields"):
        body.append(_para("Main fields", "Heading1"))
        body.append(_table([["Field", "Value", "Check", "Note"]] +
                           [[f["field"], f["value"], CHECK[f["check"]], f["note"]] for f in summary["fields"]]))
    for r in results:
        body.append(_para(f"Page {r['page']} ({r['type']})", "Heading1"))
        body += [_para(line) for line in r["final_text"].splitlines() if line.strip()]
        for k, t in enumerate(r.get("tables", []), 1):
            body.append(_para(f"Table {k}" if len(r["tables"]) > 1 else "Table", "Heading2"))
            body.append(_table(t["rows"]))
        if translations and r["page"] in translations:
            body.append(_para("Translation", "Heading2"))
            body += [_para(line) for line in translations[r["page"]].get("text", "").splitlines() if line.strip()]
    document = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {W}><w:body>'
                + "".join(body) + PAGE + "</w:body></w:document>")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("_rels/.rels", RELS)
        z.writestr("word/_rels/document.xml.rels", DOC_RELS)
        z.writestr("word/styles.xml", STYLES)
        z.writestr("word/document.xml", document)
    return buf.getvalue()


def main():
    import pipeline as P
    from summary import summarize
    out = Path(__file__).resolve().parent.parent / "output" / "export"
    out.mkdir(parents=True, exist_ok=True)
    for path in sys.argv[1:]:
        doc = P.open_document(Path(path).read_bytes(), Path(path).name)
        results = P.process_pages(list(doc), "Auto", "auto", workers=P.READ_WORKERS)
        P.drop_running_lines(results)
        s = summarize(results, Path(path).name)
        stem = Path(path).stem
        (out / f"{stem}.xlsx").write_bytes(to_excel(results, s))
        (out / f"{stem}.docx").write_bytes(to_word(results, s))
        print(f"{path}: saved {out / (stem + '.xlsx')} and {out / (stem + '.docx')}")


if __name__ == "__main__":
    main()
