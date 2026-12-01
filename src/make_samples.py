"""
make_samples.py - builds the 20 test documents in samples/ plus samples/labels.csv.

How it works, in plain words:
  * "Digital" pages are written with PyMuPDF, so their text is real, selectable text.
  * "Scanned" pages are made by drawing a digital page, turning it into a picture,
    then roughing the picture up (tilt, noise, blur, low contrast). The picture is
    put into the PDF with NO text layer, exactly like a real scanner would.
  * All company names, people and numbers are made up.

Run it from the project folder:   python src/make_samples.py
"""

import csv
import io
import random
from pathlib import Path

import pymupdf as fitz  # PyMuPDF (newer name; "fitz" is the old one)
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageOps

random.seed(42)  # same "random" noise every run, so the samples never change

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "samples"
OUT.mkdir(exist_ok=True)

A4 = fitz.paper_rect("a4")  # 595 x 842 points
MARGIN = 50
LABELS = []  # rows for labels.csv
TRUTH_DIR = OUT / "truth"   # the exact text printed on each scanned/photo page = answer key for OCR
PENDING_TRUTH = []          # (page number, text) for the document being built; written by save()


def html_text(html, css=None):
    """The real text of an HTML page (what OCR should read back once it is turned into a scan)."""
    tmp = fitz.open()
    add_html_page(tmp, html, css or BASE_CSS)
    return tmp[0].get_text()


def write_truth(stem, page, text):
    TRUTH_DIR.mkdir(exist_ok=True)
    (TRUTH_DIR / f"{stem}_p{page}.txt").write_text(text.strip() + "\n", encoding="utf-8")


def label(file, page, page_type, language, notes):
    LABELS.append([file, page, page_type, language, notes])


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
BASE_CSS = """
* { font-family: sans-serif; }
body { font-size: 11px; line-height: 1.45; color: #111; }
h1 { font-size: 20px; margin: 0 0 6px 0; }
h2 { font-size: 14px; margin: 10px 0 4px 0; }
p  { margin: 0 0 7px 0; text-align: justify; }
table { border-collapse: collapse; width: 100%; }
td, th { padding: 3px 5px; font-size: 10px; text-align: left; }
.b td, .b th { border: 1px solid #333; }
.b th { background: #ddd; }
.r { text-align: right; }
.small { font-size: 9px; color: #555; }
"""


def body_rect(top=MARGIN, bottom=MARGIN):
    return fitz.Rect(MARGIN, top, A4.width - MARGIN, A4.height - bottom)


def add_html_page(doc, html, css=BASE_CSS, rect=None):
    """New A4 page with HTML content. PyMuPDF shapes Hindi/Tamil/Chinese correctly."""
    page = doc.new_page(width=A4.width, height=A4.height)
    spare = page.insert_htmlbox(rect or body_rect(), html, css=css)
    if spare[0] < 0:
        raise RuntimeError("HTML did not fit on the page: " + html[:60])
    return page


def page_to_image(page, dpi):
    pix = page.get_pixmap(dpi=dpi)
    return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")


def html_to_image(html, css=BASE_CSS, dpi=150):
    tmp = fitz.open()
    add_html_page(tmp, html, css)
    return page_to_image(tmp[0], dpi)


def scanify(img, tilt=0.0, noise=0, blur=0.0, contrast=1.0, brightness=1.0,
            speckles=0, gray=True, yellow=False):
    """Make a clean page picture look like a scanner/photocopier output."""
    if gray:
        img = ImageOps.grayscale(img).convert("RGB")
    if yellow:  # old paper tint
        img = ImageChops.multiply(img, Image.new("RGB", img.size, (245, 236, 210)))
    if tilt:
        img = img.rotate(tilt, resample=Image.BICUBIC, expand=False, fillcolor=(255, 255, 255))
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    if contrast != 1.0:
        img = ImageEnhance.Contrast(img).enhance(contrast)
    if brightness != 1.0:
        img = ImageEnhance.Brightness(img).enhance(brightness)
    if noise:  # grain centred on 128, so adding (grain - 128) adds +/- noise without darkening the page
        grain = Image.effect_noise(img.size, noise).convert("RGB")
        img = ImageChops.add(img, grain, scale=1.0, offset=-128)
    if speckles:
        d = ImageDraw.Draw(img)
        w, h = img.size
        for _ in range(speckles):
            x, y, r = random.randint(0, w), random.randint(0, h), random.choice([1, 1, 1, 2, 3])
            d.ellipse([x, y, x + r, y + r], fill=(30, 30, 30))
    return img


def add_image_page(doc, img, quality=70, rotate_page=0):
    """Put a picture onto a full A4 page (no text layer) - this is a 'scan'."""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    w, h = (A4.height, A4.width) if img.width > img.height else (A4.width, A4.height)
    page = doc.new_page(width=w, height=h)
    page.insert_image(page.rect, stream=buf.getvalue())
    if rotate_page:
        page.set_rotation(rotate_page)
    return page


def scanned_page(doc, html, dpi=150, quality=70, css=BASE_CSS, **rough):
    add_image_page(doc, scanify(html_to_image(html, css, dpi), **rough), quality)
    PENDING_TRUTH.append((len(doc), html_text(html, css)))


def save(doc, name):
    for page, text in PENDING_TRUTH:
        write_truth(Path(name).stem, page, text)
    PENDING_TRUTH.clear()
    doc.set_metadata({"title": name, "author": "Document AI Pipeline test set", "creator": "make_samples.py"})
    doc.save(OUT / name, garbage=4, deflate=True)
    print(f"  made {name}  ({len(doc)} page{'s' if len(doc) > 1 else ''})")


LOREM = [
    "Brightwave Logistics moves dry goods between Pune, Nagpur and Indore using a fleet of 140 trucks "
    "and three cross-dock warehouses. This report covers the second quarter of the 2026 financial year.",
    "Average delivery time fell from 3.4 days to 2.9 days after the new routing software went live in May. "
    "On-time delivery rose to 94.1 percent, the highest figure since the company was founded in 2015.",
    "Fuel remains the largest single cost at 38 percent of operating spend. The team trialled two electric "
    "vans on short city routes and will publish the results in the next quarterly report.",
    "Customer complaints dropped by a fifth, mostly because of better tracking messages. The most common "
    "remaining complaint is late notice when a delivery window changes on the same day.",
    "Next quarter the company plans to open a fourth warehouse near Raipur, hire 35 more drivers and move "
    "all paper delivery notes onto a mobile app so drivers no longer carry printed sheets.",
]


# --------------------------------------------------------------------------- #
# The 20 samples
# --------------------------------------------------------------------------- #
def s01():
    doc = fitz.open()
    html = "<h1>Brightwave Logistics - Quarterly Note</h1><p class='small'>Q2 FY2026 | Internal</p>"
    html += "".join(f"<p>{p}</p>" for p in LOREM * 2)
    add_html_page(doc, html)
    save(doc, "sample_01.pdf")
    label("sample_01.pdf", 1, "text", "en", "Single-page digital text. Easiest case: direct extraction.")


def s02():
    doc = fitz.open()
    chapters = ["Scope of the policy", "Who the policy covers", "Leave and attendance",
                "Travel and expenses", "Data and device use"]
    for i, title in enumerate(chapters[:4], start=1):
        html = f"<h2>Section {i}. {title}</h2>"
        html += "".join(f"<p>{p}</p>" for p in random.sample(LOREM, 5) + random.sample(LOREM, 4))
        page = add_html_page(doc, html, rect=body_rect(top=75, bottom=70))
        # Header and footer repeated on every page
        page.insert_text((MARGIN, 40), "Orchid Valley Foods Pvt Ltd  |  Employee Handbook v3.2",
                         fontsize=9, color=(0.4, 0.4, 0.4))
        page.draw_line((MARGIN, 48), (A4.width - MARGIN, 48), color=(0.6, 0.6, 0.6), width=0.5)
        page.insert_text((MARGIN, A4.height - 35), "Confidential - for internal use only",
                         fontsize=8, color=(0.4, 0.4, 0.4))
        page.insert_text((A4.width - MARGIN - 60, A4.height - 35), f"Page {i} of 4",
                         fontsize=8, color=(0.4, 0.4, 0.4))
    save(doc, "sample_02.pdf")
    for p in range(1, 5):
        label("sample_02.pdf", p, "text", "en",
              "Multi-page text. Repeating header/footer + page number should be detected and dropped.")


def s03():
    doc = fitz.open()
    page = doc.new_page(width=A4.width, height=A4.height)
    page.insert_htmlbox(fitz.Rect(MARGIN, 45, A4.width - MARGIN, 110),
                        "<h1>The Monsoon Ledger</h1><p class='small'>Newsletter of the Kestrel Co-operative "
                        "Bank staff club - Issue 14</p>", css=BASE_CSS)
    gap = 20
    colw = (A4.width - 2 * MARGIN - gap) / 2
    left = "<h2>Club picnic a success</h2>" + "".join(f"<p>{p}</p>" for p in LOREM[:4])
    right = "<h2>New branch in Nashik</h2>" + "".join(f"<p>{p}</p>" for p in LOREM[1:5])
    page.insert_htmlbox(fitz.Rect(MARGIN, 120, MARGIN + colw, A4.height - MARGIN), left, css=BASE_CSS)
    page.insert_htmlbox(fitz.Rect(MARGIN + colw + gap, 120, A4.width - MARGIN, A4.height - MARGIN),
                        right, css=BASE_CSS)
    save(doc, "sample_03.pdf")
    label("sample_03.pdf", 1, "text", "en",
          "Two-column layout. Reading order must be left column then right column, not line-by-line across.")


def invoice_html(company, client, items, number, tax_label="GST 18%", bordered=True):
    rows = "".join(
        f"<tr><td>{i}</td><td>{d}</td><td class='r'>{q}</td><td class='r'>{p:,.2f}</td>"
        f"<td class='r'>{q * p:,.2f}</td></tr>" for i, (d, q, p) in enumerate(items, 1))
    sub = sum(q * p for _, q, p in items)
    tax = round(sub * 0.18, 2)
    return (f"<h1>{company}</h1><p class='small'>12 Industrial Estate, Phase II, Coimbatore 641021 | "
            f"GSTIN 33ABCDE0000Z9Z9 (SAMPLE)</p><h2>TAX INVOICE  No. {number}</h2>"
            f"<p>Bill to: <b>{client}</b><br>Date: 14-10-2026 &nbsp; Due: 13-11-2026</p>"
            f"<table class='{'b' if bordered else ''}'><tr><th>#</th><th>Description</th>"
            f"<th class='r'>Qty</th><th class='r'>Rate (INR)</th><th class='r'>Amount (INR)</th></tr>{rows}"
            f"<tr><td></td><td></td><td></td><td class='r'>Subtotal</td><td class='r'>{sub:,.2f}</td></tr>"
            f"<tr><td></td><td></td><td></td><td class='r'>{tax_label}</td><td class='r'>{tax:,.2f}</td></tr>"
            f"<tr><td></td><td></td><td></td><td class='r'><b>Total</b></td>"
            f"<td class='r'><b>{sub + tax:,.2f}</b></td></tr></table>"
            "<p class='small'><br>Payment by bank transfer within 30 days. Thank you for your business.</p>")


INVOICE_ITEMS = [("Corrugated boxes 18x12x10", 500, 22.5), ("Stretch wrap roll 500mm", 40, 310.0),
                 ("Pallet, heat-treated pine", 25, 640.0), ("Packing tape, brown, 48mm", 120, 38.0),
                 ("Bubble wrap 1m x 50m", 10, 899.0), ("Edge protector 50x50x1000", 200, 14.75)]


def s04():
    doc = fitz.open()
    add_html_page(doc, invoice_html("Sunridge Packaging Co.", "Brightwave Logistics", INVOICE_ITEMS,
                                    "SRP/2026/0417"))
    save(doc, "sample_04.pdf")
    label("sample_04.pdf", 1, "table", "en",
          "Bordered invoice table with header + totals rows. Grid lines present (Camelot 'lattice').")


def s05():
    doc = fitz.open()
    random.seed(5)
    bal = 84250.00
    rows = []
    descs = ["UPI/Grocery Mart", "NEFT/Salary Tealeaf Tech", "ATM WDL Andheri", "POS/Fuelstop",
             "IMPS/R Sharma", "ECS/Electricity Board", "UPI/Cafe Lumen", "Interest credit"]
    for d in range(1, 61):
        desc = random.choice(descs)
        amt = round(random.uniform(150, 9000), 2)
        credit = desc.startswith(("NEFT/Salary", "Interest", "IMPS"))
        if desc.startswith("NEFT/Salary"):
            amt = 72000.00
        bal += amt if credit else -amt
        day = f"{(d - 1) // 2 + 1:02d}-09-2026"
        rows.append(f"<tr><td>{day}</td><td>{desc}</td><td class='r'>{'' if credit else f'{amt:,.2f}'}</td>"
                    f"<td class='r'>{f'{amt:,.2f}' if credit else ''}</td><td class='r'>{bal:,.2f}</td></tr>")
    head = ("<tr><th>Date</th><th>Narration</th><th class='r'>Withdrawal</th><th class='r'>Deposit</th>"
            "<th class='r'>Balance</th></tr>")
    top = ("<h1>Kestrel Co-operative Bank</h1><p>Statement of account for <b>MEERA ILLUSTRATIVE</b> "
           "| Savings A/c 0000 1234 5678 (SAMPLE) | 01-09-2026 to 30-09-2026</p>"
           "<p>Opening balance: INR 84,250.00</p>")
    add_html_page(doc, top + f"<table class='b'>{head}{''.join(rows[:38])}</table>"
                  "<p class='small'>Continued on next page...</p>")
    add_html_page(doc, f"<table class='b'>{head}{''.join(rows[38:])}</table>"
                  f"<p><b>Closing balance: INR {bal:,.2f}</b></p>"
                  "<p class='small'>This is a computer-generated statement. Fictional data for testing.</p>")
    save(doc, "sample_05.pdf")
    label("sample_05.pdf", 1, "table", "en", "Bank statement page 1 of 2. Table continues on next page.")
    label("sample_05.pdf", 2, "table", "en",
          "Bank statement page 2. Same table continues with repeated header - must be stitched to page 1.")


def s06():
    doc = fitz.open()
    items = [("Basmati rice, 5 kg", "RC-05", "640.00"), ("Toor dal, 1 kg", "DL-01", "168.00"),
             ("Sunflower oil, 1 L", "OL-01", "155.00"), ("Sugar, 1 kg", "SG-01", "48.00"),
             ("Tea leaves, 500 g", "TE-05", "275.00"), ("Wheat flour, 10 kg", "WF-10", "430.00"),
             ("Turmeric powder, 200 g", "SP-02", "62.00"), ("Rock salt, 1 kg", "ST-01", "35.00"),
             ("Cashews, 250 g", "DF-25", "310.00"), ("Green cardamom, 50 g", "SP-05", "145.00"),
             ("Ghee, 500 ml", "GH-05", "330.00"), ("Poha, 1 kg", "PH-01", "70.00")]
    rows = "".join(f"<tr><td>{a}</td><td>{b}</td><td class='r'>{c}</td></tr>" for a, b, c in items)
    add_html_page(doc, "<h1>Harvest Lane Wholesale - Price List</h1>"
                       "<p class='small'>Valid from 1 November 2026. Prices in INR, excluding GST.</p><br>"
                       "<table><tr><th>Item</th><th>Code</th><th class='r'>Price</th></tr>" + rows +
                       "</table><p class='small'><br>Minimum order INR 5,000. Free delivery within 10 km.</p>")
    save(doc, "sample_06.pdf")
    label("sample_06.pdf", 1, "table", "en",
          "Borderless table (no grid lines). Columns found only by alignment (Camelot 'stream').")


def s07():
    doc = fitz.open()
    html = ("<h1>Riverstone Housing Society</h1><h2>Notice of Annual General Meeting</h2>"
            + "".join(f"<p>{p}</p>" for p in LOREM[:4]) +
            "<p>All members are requested to attend on Sunday, 14 December 2026 at 10:30 am in the "
            "community hall. Please bring your membership card.</p><p><br>Secretary</p>")
    scanned_page(doc, html, dpi=200, quality=85, tilt=0.3, noise=8)
    save(doc, "sample_07.pdf")
    label("sample_07.pdf", 1, "scanned", "en",
          "Clean scan (200 dpi, tiny tilt, light grain). No text layer. OCR should be near-perfect.")


def s08():
    doc = fitz.open()
    html = invoice_html("Copperleaf Traders", "Harvest Lane Wholesale", INVOICE_ITEMS[:5], "CLT-88213")
    scanned_page(doc, html, dpi=150, quality=55, tilt=-3.5, noise=40, blur=0.6, contrast=0.8,
                 speckles=900, yellow=True, gray=False)
    save(doc, "sample_08.pdf")
    label("sample_08.pdf", 1, "scanned", "en",
          "Scanned invoice WITH a bordered table, skewed -3.5 deg, noisy, speckled, yellowed. "
          "Needs deskew + denoise before OCR; table grid must be found in the image.")


def s09():
    doc = fitz.open()
    html1 = ("<h1>Delivery Challan</h1><p>From: Brightwave Logistics, Nagpur depot</p>"
             "<p>To: Riverstone Housing Society, Pune</p>" + "".join(f"<p>{p}</p>" for p in LOREM[:3]))
    # Very poor, but a person can still read it (if nobody can read it, there's no answer to grade OCR against)
    scanned_page(doc, html1, dpi=110, quality=35, tilt=1.8, noise=28, blur=0.7, contrast=0.6,
                 brightness=1.1, speckles=1500)
    # Page 2: the page was fed into the scanner sideways - the content is turned 90 degrees
    img = scanify(html_to_image("<h2>Goods received - remarks</h2>" +
                                "".join(f"<p>{p}</p>" for p in LOREM[2:5]), dpi=110),
                  tilt=-1.0, noise=25, blur=0.6, contrast=0.65, speckles=1000)
    add_image_page(doc, img.rotate(90, expand=True), quality=35)
    PENDING_TRUTH.append((2, html_text("<h2>Goods received - remarks</h2>" + "".join(f"<p>{p}</p>" for p in LOREM[2:5]))))
    save(doc, "sample_09.pdf")
    label("sample_09.pdf", 1, "scanned", "en",
          "Very poor scan: 110 dpi, blur, grain, specks, faded, JPEG artefacts. Hard for OCR but still "
          "human-readable. Expect lower OCR confidence -> may need review.")
    label("sample_09.pdf", 2, "scanned", "en",
          "Poor scan AND sideways (content rotated 90 deg, landscape page). Needs orientation detection.")


def text_mask(html, dpi=150, css=BASE_CSS):
    """Render text black-on-white and return a tight mask (white = ink) to paint words INTO a picture."""
    ink = ImageOps.invert(ImageOps.grayscale(html_to_image(html, css, dpi)))
    return ink.crop(ink.getbbox())


def make_logo(text, color, size=(420, 120)):
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    d.ellipse([10, 10, 100, 110], fill=color)
    d.polygon([(55, 25), (90, 95), (20, 95)], fill="white")
    mask = text_mask(f"<p style='font-size:30px;font-weight:bold'>{text}</p>", dpi=110)
    img.paste(color, (115, (size[1] - mask.height) // 2), mask)
    return img


def banner(text, sub, colors, size=(1200, 520)):
    """A photo-like gradient picture with the words drawn INTO the pixels (not real text)."""
    img = Image.new("RGB", size)
    d = ImageDraw.Draw(img)
    (r1, g1, b1), (r2, g2, b2) = colors
    for y in range(size[1]):
        t = y / size[1]
        d.line([(0, y), (size[0], y)], fill=(int(r1 + (r2 - r1) * t), int(g1 + (g2 - g1) * t),
                                             int(b1 + (b2 - b1) * t)))
    for _ in range(25):  # soft "hills"
        x, y, r = random.randint(0, size[0]), random.randint(size[1] // 2, size[1]), random.randint(60, 200)
        d.ellipse([x - r, y - r, x + r, y + r], fill=(r2 // 2, g2 // 2 + 40, b2 // 2))
    mask = text_mask(f"<p style='font-size:38px;font-weight:bold'>{text}</p>"
                     f"<p style='font-size:18px'>{sub}</p>", dpi=150)
    if mask.width > size[0] - 100:
        mask = mask.resize((size[0] - 100, int(mask.height * (size[0] - 100) / mask.width)))
    img.paste((20, 20, 20), (63, 53), mask)      # soft shadow
    img.paste((255, 255, 255), (60, 50), mask)   # white headline baked into the pixels
    return img


def png_bytes(img, fmt="PNG"):
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=85)
    return buf.getvalue()


def s10():
    doc = fitz.open()
    page = doc.new_page(width=A4.width, height=A4.height)
    page.insert_image(fitz.Rect(MARGIN, 30, MARGIN + 180, 90), stream=png_bytes(make_logo("Azure Peak", (20, 90, 170))))
    page.insert_image(fitz.Rect(0, 100, A4.width, 360),
                      stream=png_bytes(banner("Azure Peak Retreats", "Three nights in the hills from INR 18,999",
                                              ((40, 120, 200), (120, 200, 120))), "JPEG"))
    page.insert_htmlbox(fitz.Rect(MARGIN, 375, A4.width - MARGIN, 470),
                        "<h2>Why stay with us</h2><p>Wake up to mist over the valley, walk the tea trails and "
                        "end the day by the bonfire. Every room has a private balcony.</p>", css=BASE_CSS)
    w = (A4.width - 2 * MARGIN - 20) / 2
    page.insert_image(fitz.Rect(MARGIN, 480, MARGIN + w, 680),
                      stream=png_bytes(banner("Family Suite", "Sleeps 4 - breakfast included",
                                              ((200, 120, 60), (240, 200, 120)), (800, 560)), "JPEG"))
    page.insert_image(fitz.Rect(MARGIN + w + 20, 480, A4.width - MARGIN, 680),
                      stream=png_bytes(banner("Spa Weekend", "20% off on Fridays",
                                              ((90, 40, 120), (200, 120, 180)), (800, 560)), "JPEG"))
    page.insert_htmlbox(fitz.Rect(MARGIN, 700, A4.width - MARGIN, 800),
                        "<p class='small'>Book at azurepeak.example | +91 00000 00000 (sample)</p>", css=BASE_CSS)
    save(doc, "sample_10.pdf")
    label("sample_10.pdf", 1, "mixed", "en",
          "Image-heavy brochure: logo + 3 photos with headline text BAKED INTO the pictures, plus a little "
          "real text. Real text via PyMuPDF; text inside images needs OCR.")


def s11():
    doc = fitz.open()
    add_html_page(doc, "<h1>Site Inspection Pack</h1>" + "".join(f"<p>{p}</p>" for p in LOREM))
    scanned_page(doc, "<h2>Signed inspection sheet</h2>" + "".join(f"<p>{p}</p>" for p in LOREM[1:4]),
                 dpi=150, quality=60, tilt=1.2, noise=25)
    add_html_page(doc, invoice_html("Sunridge Packaging Co.", "Site 7, Hinjewadi", INVOICE_ITEMS[2:], "SRP/2026/0533"))
    page = doc.new_page(width=A4.width, height=A4.height)
    page.insert_image(page.rect, stream=png_bytes(
        banner("Site photo - Block C", "Taken 03-11-2026", ((110, 110, 120), (160, 150, 130)), (1240, 1754)),
        "JPEG"), keep_proportion=False)
    PENDING_TRUTH.append((4, "Site photo - Block C\nTaken 03-11-2026"))
    doc.new_page(width=A4.width, height=A4.height)  # blank page
    save(doc, "sample_11.pdf")
    label("sample_11.pdf", 1, "text", "en", "Mixed file, page 1: normal digital text.")
    label("sample_11.pdf", 2, "scanned", "en", "Mixed file, page 2: scanned page (image only).")
    label("sample_11.pdf", 3, "table", "en", "Mixed file, page 3: digital bordered table.")
    label("sample_11.pdf", 4, "image", "en",
          "Mixed file, page 4: full-page photo with a caption baked in. Not a scan of a document.")
    label("sample_11.pdf", 5, "blank", "none", "Mixed file, page 5: blank page - should be skipped.")


HINDI = [
    "भारत में डिजिटल भुगतान तेज़ी से बढ़ रहा है। छोटे दुकानदार भी अब मोबाइल फ़ोन से पैसे लेते हैं।",
    "इस रिपोर्ट में पिछले तीन महीनों के बिक्री आँकड़े दिए गए हैं। कुल बिक्री में बारह प्रतिशत की बढ़त हुई है।",
    "ग्राहकों ने तेज़ डिलीवरी और बेहतर पैकिंग की सराहना की। अगले साल हम दो नए गोदाम खोलने की योजना बना रहे हैं।",
    "कर्मचारियों के लिए नया प्रशिक्षण कार्यक्रम जनवरी से शुरू होगा। इसमें सुरक्षा और ग्राहक सेवा पर ध्यान दिया जाएगा।",
]
HI_CSS = BASE_CSS.replace("font-size: 11px", "font-size: 13px")


def s12():
    doc = fitz.open()
    add_html_page(doc, "<h1>गुलमोहर ट्रेडर्स - तिमाही रिपोर्ट</h1>" + "".join(f"<p>{p}</p>" for p in HINDI * 3),
                  css=HI_CSS)
    save(doc, "sample_12.pdf")
    label("sample_12.pdf", 1, "text", "hi", "Hindi (Devanagari) digital text. Text layer EXISTS but conjuncts/matras extract "
          "garbled (common in real Indic PDFs). Needs a text-quality check + OCR fallback.")


def s13():
    doc = fitz.open()
    rows = [("चावल (Rice)", "50 kg", "2,750"), ("दाल (Lentils)", "20 kg", "2,400"),
            ("चीनी (Sugar)", "25 kg", "1,150"), ("तेल (Oil)", "15 L", "2,325")]
    table = "".join(f"<tr><td>{a}</td><td>{b}</td><td class='r'>{c}</td></tr>" for a, b, c in rows)
    add_html_page(doc, "<h1>Gulmohar Traders - मासिक ऑर्डर / Monthly Order</h1>"
                       f"<p>{HINDI[0]}</p><p>This order is for the November 2026 restock of the Indore store. "
                       "कृपया डिलीवरी 5 दिसंबर से पहले करें। Please call before delivery.</p>"
                       "<table class='b'><tr><th>सामान / Item</th><th>मात्रा / Qty</th>"
                       f"<th class='r'>राशि / Amount (INR)</th></tr>{table}"
                       "<tr><td><b>कुल / Total</b></td><td></td><td class='r'><b>8,625</b></td></tr></table>"
                       f"<p><br>{HINDI[2]}</p><p>Thank you for your continued business.</p>", css=HI_CSS)
    save(doc, "sample_13.pdf")
    label("sample_13.pdf", 1, "table", "hi+en",
          "Hindi + English in the same paragraphs and in table cells, plus a bordered table. "
          "Language must be detected per block, not per page. Hindi parts extract partly garbled.")


def s14():
    doc = fitz.open()
    scanned_page(doc, "<h1>सूचना</h1>" + "".join(f"<p>{p}</p>" for p in HINDI * 2), css=HI_CSS,
                 dpi=150, quality=55, tilt=-1.5, noise=30, blur=0.5, speckles=600)
    # PDF text extraction garbles Hindi (see sample_12), so the answer key uses the original sentences
    PENDING_TRUTH[-1] = (1, "सूचना\n" + "\n".join(HINDI * 2))
    save(doc, "sample_14.pdf")
    label("sample_14.pdf", 1, "scanned", "hi",
          "Scanned Hindi notice (tilted, noisy). Tests Devanagari OCR (Tesseract 'hin', PaddleOCR, EasyOCR).")


def stamp_png(text="华瑞贸易有限公司", sub="财务专用章"):
    size = 400
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    red = (205, 30, 40, 200)
    d.ellipse([12, 12, size - 12, size - 12], outline=red, width=14)
    cx = cy = size // 2
    star = [(cx, cy - 55), (cx + 16, cy - 15), (cx + 55, cy - 15), (cx + 22, cy + 10), (cx + 35, cy + 50),
            (cx, cy + 25), (cx - 35, cy + 50), (cx - 22, cy + 10), (cx - 55, cy - 15), (cx - 16, cy - 15)]
    d.polygon(star, fill=red)
    for txt, px, y in [(text, 40, 85), (sub, 30, 285)]:
        mask = text_mask(f"<p style='font-size:{px}px;font-weight:bold'>{txt}</p>", dpi=150)
        w = 290 if txt == text else 180
        mask = mask.resize((w, int(mask.height * w / mask.width))).point(lambda v: 210 if v > 90 else 0)
        layer = Image.new("RGBA", mask.size, red)
        layer.putalpha(mask)
        img.alpha_composite(layer, ((size - w) // 2, y))
    return img.rotate(-12, resample=Image.BICUBIC)


def s15():
    doc = fitz.open()
    items = [("不锈钢螺丝 M6", 2000, 0.35), ("铝合金型材 6063", 300, 18.5), ("包装纸箱 40x30x30", 800, 2.8),
             ("LED 灯条 5米", 150, 26.0)]
    rows = "".join(f"<tr><td>{i}</td><td>{d}</td><td class='r'>{q}</td><td class='r'>{p:.2f}</td>"
                   f"<td class='r'>{q * p:,.2f}</td></tr>" for i, (d, q, p) in enumerate(items, 1))
    total = sum(q * p for _, q, p in items)
    add_html_page(doc, "<h1>华瑞贸易有限公司</h1><p class='small'>Huarui Trading Co., Ltd. (fictional) | "
                       "宁波市北仑区 示例路 88 号</p><h2>商业发票 Commercial Invoice No. HR-2026-1107</h2>"
                       "<p>买方 Buyer: Sunridge Packaging Co., Coimbatore, India<br>日期 Date: 2026-11-07 "
                       "&nbsp; 付款方式: T/T 30 天</p><table class='b'><tr><th>序号</th><th>品名 Description</th>"
                       f"<th class='r'>数量 Qty</th><th class='r'>单价 USD</th><th class='r'>金额 USD</th></tr>{rows}"
                       f"<tr><td></td><td><b>合计 Total</b></td><td></td><td></td><td class='r'><b>{total:,.2f}</b>"
                       "</td></tr></table><p><br>备注：货物已检验合格，请于收货后七日内确认。</p>"
                       "<p><br>卖方签章 Seller's stamp:</p>", css=HI_CSS)
    spot = doc[0].search_for("Seller")[0]  # put the stamp over the signature line, like a real one
    doc[0].insert_image(fitz.Rect(spot.x0 + 20, spot.y0 - 60, spot.x0 + 190, spot.y0 + 110),
                        stream=png_bytes(stamp_png()))
    save(doc, "sample_15.pdf")
    label("sample_15.pdf", 1, "table", "zh+en",
          "Chinese supplier invoice (Simplified Chinese with some English) + bordered table + red company "
          "stamp image overlapping the signature area. Stamp text is inside an image.")


def s16():
    doc = fitz.open()
    blocks = [
        ("Français", "Lampe de bureau LED Lumen-7", "Lampe de bureau pliable avec trois niveaux de luminosité et "
         "un port USB-C. Idéale pour la lecture et le travail à domicile. Consommation : 7 W.",
         ["Couleur : blanc mat", "Garantie : 2 ans", "Prix conseillé : 39,90 €"]),
        ("Español", "Lámpara de escritorio LED Lumen-7", "Lámpara de escritorio plegable con tres niveles de "
         "brillo y puerto USB-C. Perfecta para leer y trabajar desde casa. Consumo: 7 W.",
         ["Color: blanco mate", "Garantía: 2 años", "Precio recomendado: 39,90 €"]),
        ("Deutsch", "LED-Schreibtischlampe Lumen-7", "Faltbare Schreibtischlampe mit drei Helligkeitsstufen und "
         "USB-C-Anschluss. Ideal zum Lesen und für das Arbeiten im Homeoffice. Verbrauch: 7 W.",
         ["Farbe: Mattweiß", "Garantie: 2 Jahre", "Unverbindliche Preisempfehlung: 39,90 €"]),
    ]
    html = "<h1>Northgleam Home - Product Sheet / Fiche produit / Ficha / Produktblatt</h1>"
    for lang, title, text, specs in blocks:
        html += f"<h2>{lang}: {title}</h2><p>{text}</p><ul>" + "".join(f"<li>{s}</li>" for s in specs) + "</ul>"
    html += ("<table class='b'><tr><th>Ref.</th><th>FR</th><th>ES</th><th>DE</th></tr>"
             "<tr><td>LM7-W</td><td>Blanc</td><td>Blanco</td><td>Weiß</td></tr>"
             "<tr><td>LM7-B</td><td>Noir</td><td>Negro</td><td>Schwarz</td></tr></table>")
    add_html_page(doc, html, css=HI_CSS)
    save(doc, "sample_16.pdf")
    label("sample_16.pdf", 1, "table", "fr+es+de",
          "Same product in French, Spanish and German sections + small table. Accented letters (é ñ ß ü). "
          "Language detection must split by section.")


TAMIL = [
    "தமிழ்நாட்டில் விவசாயம் முக்கியமான தொழிலாக உள்ளது. நெல், கரும்பு மற்றும் வாழை அதிகம் பயிரிடப்படுகின்றன.",
    "இந்த ஆண்டு பருவமழை நன்றாக பெய்ததால் விளைச்சல் அதிகரித்துள்ளது. விவசாயிகள் மகிழ்ச்சியாக உள்ளனர்.",
    "புதிய நீர்ப்பாசன திட்டம் அடுத்த மாதம் தொடங்கும். இதனால் ஆயிரம் ஏக்கர் நிலம் பயன்பெறும்.",
]


def s17():
    doc = fitz.open()
    add_html_page(doc, "<h1>மருதம் விவசாய கூட்டுறவு சங்கம்</h1><h2>ஆண்டு அறிக்கை 2026</h2>"
                       + "".join(f"<p>{p}</p>" for p in TAMIL * 3), css=HI_CSS)
    save(doc, "sample_17.pdf")
    label("sample_17.pdf", 1, "text", "ta", "Tamil digital text. Text layer EXISTS but extracts garbled "
          "(same issue as sample_12). Needs a text-quality check + OCR fallback.")


def draw_form(page, title, subtitle, fields, top=160, label_w=150, row_h=36, boxes=False):
    """Draw a simple printed form at exact positions. Returns the baseline y of each field."""
    page.insert_text((MARGIN, 70), title, fontsize=20, fontname="hebo")
    page.insert_text((MARGIN, 96), subtitle, fontsize=13, fontname="hebo")
    ys = []
    for i, f in enumerate(fields):
        y = top + i * row_h
        if boxes:  # bordered key/value table
            page.draw_rect(fitz.Rect(MARGIN, y - 22, MARGIN + label_w, y + 10), color=(0.2, 0.2, 0.2),
                           fill=(0.88, 0.88, 0.88), width=0.7)
            page.draw_rect(fitz.Rect(MARGIN + label_w, y - 22, A4.width - MARGIN, y + 10),
                           color=(0.2, 0.2, 0.2), width=0.7)
            page.insert_text((MARGIN + 6, y), f, fontsize=10.5, fontname="hebo")
        else:      # label + line to write on
            page.insert_text((MARGIN, y), f, fontsize=11)
            page.draw_line((MARGIN + label_w, y + 3), (A4.width - MARGIN, y + 3), color=(0.3, 0.3, 0.3), width=0.7)
        ys.append(y)
    return ys


def s18():
    from PIL import ImageFont
    fields = [("Name", "Kavya Imaginary"), ("Flat number", "C - 304"), ("Visitor name", "Arjun (cousin)"),
              ("Car number", "MH 12 AB 0000"), ("Dates", "20 Dec to 22 Dec 2026"),
              ("Reason", "family wedding, staying 2 nights"), ("Signature", "K. Imaginary")]
    tmp = fitz.open()
    page = tmp.new_page(width=A4.width, height=A4.height)
    ys = draw_form(page, "Riverstone Housing Society", "Visitor Parking Request Form", [f for f, _ in fields])
    page.insert_text((MARGIN, ys[-1] + 60), "Office use only:  approved  /  not approved", fontsize=9,
                     color=(0.4, 0.4, 0.4))
    dpi = 150
    scale = dpi / 72
    img = page_to_image(page, dpi)
    # Handwriting: macOS handwriting font, blue ink, slightly uneven placement and size
    font_path = next((p for p in ["/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf",
                                  "/System/Library/Fonts/Noteworthy.ttc",
                                  "/System/Library/Fonts/MarkerFelt.ttc"] if Path(p).exists()), None)
    d = ImageDraw.Draw(img)
    for y, (_, value) in zip(ys, fields):
        size = random.randint(30, 36)
        font = ImageFont.truetype(font_path, size) if font_path else ImageFont.load_default()
        x = (MARGIN + 160) * scale + random.randint(-5, 25)
        d.text((x, y * scale + random.uniform(-4, 2)), value, font=font, fill=(25, 40, 120), anchor="ls")
    printed = page.get_text().splitlines()
    lines = printed[:2] + [f"{f} {v}" for f, v in fields] + printed[2 + len(fields):]
    PENDING_TRUTH.append((1, "\n".join(lines)))
    write_truth("sample_18", "1_handwriting", "\n".join(v for _, v in fields))
    doc = fitz.open()
    add_image_page(doc, scanify(img, tilt=0.8, noise=18, gray=False, speckles=300), quality=65)
    save(doc, "sample_18.pdf")
    label("sample_18.pdf", 1, "scanned", "en",
          "Printed form filled in by HAND (handwriting-style font, blue ink), scanned. Printed labels OCR "
          "fine; handwritten values need the handwriting route.")


def s19():
    doc = fitz.open()
    rows = [("Full name", "RAHUL SAMPLEKUMAR"), ("Date of birth", "01-01-1990"),
            ("Aadhaar number", "0000 1111 2222"), ("PAN", "ABCDE1234F"),
            ("Mobile", "+91 98765 43210"), ("Email", "rahul.sample@example.com"),
            ("Address", "Flat 0, Sample Residency, Test Nagar, Pune 411000"),
            ("Bank account no.", "000012345678"), ("IFSC", "FAKE0001234"),
            ("Bank", "Kestrel Co-operative Bank (fictional)")]
    page = doc.new_page(width=A4.width, height=A4.height)
    ys = draw_form(page, "Bluefin Insurance - KYC Form", "Customer details", [a for a, _ in rows],
                   top=175, label_w=140, row_h=32, boxes=True)
    page.insert_text((MARGIN, 125), "ALL DETAILS ON THIS FORM ARE FAKE SAMPLE DATA FOR PII-MASKING TESTS.",
                     fontsize=8.5, color=(0.75, 0.1, 0.1))
    page.insert_text((MARGIN, 137), "Numbers follow the real formats but belong to no one.",
                     fontsize=8.5, color=(0.75, 0.1, 0.1))
    for y, (_, value) in zip(ys, rows):
        page.insert_text((MARGIN + 148, y), value, fontsize=11)
    y = ys[-1] + 50
    page.insert_text((MARGIN, y), "Declaration", fontsize=13, fontname="hebo")
    page.insert_text((MARGIN, y + 20), "I confirm the details above are correct. I agree to the terms of the policy.",
                     fontsize=10.5)
    page.insert_text((MARGIN, y + 60), "Signature: ________________          Date: 28-11-2026", fontsize=10.5)
    # Big diagonal SAMPLE watermark, fully inside the page
    page.insert_text((150, 780), "SAMPLE - NOT REAL", fontsize=46, color=(0.85, 0.2, 0.2),
                     morph=(fitz.Point(150, 780), fitz.Matrix(30)), fill_opacity=0.25)
    save(doc, "sample_19.pdf")
    label("sample_19.pdf", 1, "table", "en",
          "KYC form (key/value table) with FAKE Aadhaar 0000 1111 2222, PAN ABCDE1234F, phone +91 98765 43210, "
          "a/c 000012345678, IFSC FAKE0001234, email. Ground truth for PII masking. SAMPLE watermark.")


def s20():
    items = [("Masala chai", 2, 30), ("Veg sandwich", 1, 90), ("Samosa (2 pc)", 1, 40), ("Bottled water", 2, 20)]
    lines = "".join(f"<tr><td>{a}</td><td class='r'>{q}</td><td class='r'>{q * p:.2f}</td></tr>" for a, q, p in items)
    sub = sum(q * p for _, q, p in items)
    css = ("* { font-family: monospace; } body { font-size: 15px; } table { width: 100%; } "
           "td { padding: 2px 0; } .r { text-align: right; } .c { text-align: center; } p { margin: 2px 0; }")
    html = ("<p class='c'><b>CAFE LUMEN</b></p><p class='c'>Shop 4, Example Street, Pune</p>"
            "<p class='c'>GSTIN 27ABCDE0000Z9Z9 (SAMPLE)</p><p>--------------------------------</p>"
            "<p>Bill: 004127 &nbsp; 28-11-2026 18:42</p><p>--------------------------------</p>"
            f"<table>{lines}</table><p>--------------------------------</p>"
            f"<table><tr><td>Subtotal</td><td class='r'>{sub:.2f}</td></tr>"
            f"<tr><td>CGST 2.5%</td><td class='r'>{sub * .025:.2f}</td></tr>"
            f"<tr><td>SGST 2.5%</td><td class='r'>{sub * .025:.2f}</td></tr>"
            f"<tr><td><b>TOTAL</b></td><td class='r'><b>{sub * 1.05:.2f}</b></td></tr></table>"
            "<p>--------------------------------</p><p class='c'>UPI paid. Thank you! Visit again.</p>")
    tmp = fitz.open()
    page = tmp.new_page(width=240, height=420)
    page.insert_htmlbox(fitz.Rect(12, 12, 228, 408), html, css=css)
    receipt = page_to_image(page, 220)
    receipt = ImageChops.multiply(receipt, Image.new("RGB", receipt.size, (250, 247, 238)))
    # Photo: receipt lying on a wooden table, slightly turned, with uneven lighting and a shadow
    W, H = 1500, 2000
    photo = Image.new("RGB", (W, H), (120, 85, 55))
    d = ImageDraw.Draw(photo)
    for y in range(0, H, 6):
        c = 110 + int(20 * random.random())
        d.line([(0, y), (W, y + random.randint(-4, 4))], fill=(c, int(c * 0.72), int(c * 0.48)), width=6)
    rec = receipt.convert("RGBA").rotate(7, expand=True, resample=Image.BICUBIC)
    shadow = Image.new("RGBA", rec.size, (0, 0, 0, 0))
    shadow.paste((0, 0, 0, 110), mask=rec.split()[3])
    shadow = shadow.filter(ImageFilter.GaussianBlur(18))
    ox, oy = (W - rec.width) // 2, (H - rec.height) // 2
    photo.paste(shadow, (ox + 25, oy + 30), shadow)
    photo.paste(rec, (ox, oy), rec)
    light = Image.radial_gradient("L").resize((W, H)).point(lambda v: 255 - v // 3)
    photo = ImageChops.multiply(photo, Image.merge("RGB", (light, light, light)))
    photo = photo.filter(ImageFilter.GaussianBlur(0.8))
    photo.save(OUT / "sample_20.jpg", quality=82)
    write_truth("sample_20", 1, page.get_text())
    print("  made sample_20.jpg  (photo)")
    label("sample_20.jpg", 1, "scanned", "en",
          "Phone PHOTO of a thermal receipt on a table: turned 7 deg, shadow, uneven light, background. "
          "Image input = 1 page. Needs crop + deskew before OCR.")


def main():
    print("Building samples in", OUT)
    for fn in [s01, s02, s03, s04, s05, s06, s07, s08, s09, s10,
               s11, s12, s13, s14, s15, s16, s17, s18, s19, s20]:
        fn()
    with open(OUT / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "page", "page_type", "language", "notes"])
        w.writerows(LABELS)
    print(f"Wrote labels.csv with {len(LABELS)} page rows.")


if __name__ == "__main__":
    main()
