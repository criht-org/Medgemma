"""Test the exact PDF branch from app.py lines 489-493."""
import io
import warnings

warnings.filterwarnings("ignore")

import fitz  # PyMuPDF
from pypdf import PdfReader


def make_text_pdf(path):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), "RADIOLOGY REPORT", fontsize=16)
    page.insert_text((72, 130), "Findings: 2.1 cm frontal meningioma.", fontsize=11)
    page.insert_text((72, 150), "Impression: Extra-axial mass, benign features.", fontsize=11)
    doc.save(path)
    doc.close()


def make_scanned_pdf(path, img="MENIGIOMA.jpg"):
    """An image-only PDF with NO text layer — what a scanner produces."""
    doc = fitz.open()
    page = doc.new_page()
    rect = page.rect
    page.insert_image(rect, filename=img)  # image fills the page, no text
    doc.save(path)
    doc.close()


def app_pdf_branch(fobj):
    """Exactly what app.py does:  context += page.extract_text() + '\n' """
    context = ""
    reader = PdfReader(fobj)
    for page in reader.pages:
        context += page.extract_text() + "\n"   # <-- the line under test
    return context


for name, maker in (("text_report.pdf", make_text_pdf), ("scanned_film.pdf", make_scanned_pdf)):
    maker(name)
    print(f"--- {name} ---")
    with open(name, "rb") as fh:
        try:
            out = app_pdf_branch(fh)
        except Exception as e:
            print(f"   CRASH: {type(e).__name__}: {e}")
            continue
    print(f"   extracted {len(out)} chars -> {out[:90]!r}")
    if not out.strip():
        print("   ⚠ EMPTY — model receives no context at all")
    print()

print("=" * 60)
print("MIME mismatch fallback (app.py line 531):")
print("=" * 60)
with open("scanned_film.pdf", "rb") as fh:
    try:
        fh.read().decode("utf-8")
        print("   decoded OK")
    except Exception as e:
        print(f"   CRASH: {type(e).__name__}: {e}")
