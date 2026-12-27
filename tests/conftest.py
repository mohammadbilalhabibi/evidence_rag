"""Small synthetic PDFs, so that the tests need no download."""

import ctypes
import io

import pypdfium2 as pdfium
import pypdfium2.raw as raw
import pytest


def add_text(pdf, page, text, x, y, size=12, angle=0):
    """Writes text with its baseline start at x, y (points from the bottom left, as PDF counts)."""
    font = pdfium.PdfFont.load_standard(pdf, "Helvetica")
    item = raw.FPDFPageObj_CreateTextObj(pdf, font, size)
    data = (text + "\0").encode("utf-16-le")
    raw.FPDFText_SetText(item, ctypes.cast(data, ctypes.POINTER(raw.FPDF_WCHAR)))
    matrix = pdfium.PdfMatrix().rotate(angle).translate(x, y)
    raw.FPDFPageObj_TransformF(item, matrix.to_raw())
    raw.FPDFPage_InsertObject(page, item)


def add_rectangle(page, left, bottom, width, height, color=(60, 90, 200)):
    """Draws a filled rectangle, like the bar of a chart."""
    item = raw.FPDFPageObj_CreateNewRect(left, bottom, width, height)
    raw.FPDFPageObj_SetFillColor(item, *color, 255)
    raw.FPDFPath_SetDrawMode(item, raw.FPDF_FILLMODE_ALTERNATE, 0)
    raw.FPDFPage_InsertObject(page, item)


def add_image(pdf, page, left, bottom, width, height):
    """Places a small gray picture, stretched to the given size."""
    item = pdfium.PdfImage.new(pdf)
    bitmap = pdfium.PdfBitmap.new_native(8, 8, raw.FPDFBitmap_BGR)
    bitmap.fill_rect((120, 130, 140, 255), 0, 0, 8, 8)
    item.set_bitmap(bitmap)
    item.set_matrix(pdfium.PdfMatrix().scale(width, height).translate(left, bottom))
    page.insert_obj(item)


def pdf_of(objects):
    """A PDF file put together byte by byte, for traps that pdfium itself never writes."""
    data, starts = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        starts.append(len(data))
        data += b"%d 0 obj %s endobj\n" % (number, body)
    table = b"".join(b"%010d 00000 n \n" % start for start in starts)
    data += (b"xref\n0 %d\n0000000000 65535 f \n%strailer << /Size %d /Root 1 0 R >>\n"
             b"startxref\n%d\n%%%%EOF" % (len(objects) + 1, table, len(objects) + 1, len(data)))
    return pdfium.PdfDocument(data)


@pytest.fixture
def make_page():
    """Function that builds a one-page PDF from texts and rectangles and returns the page.

    With `clip` (left, bottom, right, top) only the part inside this box is visible.
    """
    open_files = []

    def build(texts, rectangles=(), size=(600, 800), rotation=0, crop=None, clip=None, images=()):
        pdf = pdfium.PdfDocument.new()
        page = pdf.new_page(*size)
        for t in texts:
            add_text(pdf, page, *t)
        for r in rectangles:
            add_rectangle(page, *r)
        for i in images:
            add_image(pdf, page, *i)
        page.gen_content()
        if rotation:
            page.set_rotation(rotation)
        if crop:
            page.set_cropbox(*crop)
        open_files.append(pdf)
        if clip:                                           # it counts only after reopening the file
            left, bottom, right, top = clip
            raw.FPDFPage_TransFormWithClip(page, None, raw.FS_RECTF(left, top, right, bottom))
            data = io.BytesIO()
            pdf.save(data)
            open_files.append(pdfium.PdfDocument(data.getvalue()))
            return open_files[-1][0]
        return page

    yield build
    for pdf in open_files:
        pdf.close()


@pytest.fixture
def ligature_page():
    """A page whose font draws "Th" as one shape: the code 01 stands for two letters.

    pdfium cannot write such a file, so its few objects are put together here byte by byte.
    """
    text = b"BT /F1 20 Tf 50 100 Td (\\001is chapter) Tj ET"
    names = (b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /X def "
             b"1 begincodespacerange <00> <FF> endcodespacerange "
             b"1 beginbfchar <01> <00540068> endbfchar 1 beginbfrange <20> <7E> <0020> endbfrange "
             b"endcmap end end")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >> stream\n%s\nendstream" % (len(text), text),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 6 0 R "
        b"/Encoding << /Type /Encoding /Differences [1 /T] >> >>",
        b"<< /Length %d >> stream\n%s\nendstream" % (len(names), names),
    ]
    pdf = pdf_of(objects)
    yield pdf[0]
    pdf.close()


@pytest.fixture
def make_inherited_page():
    """A page that takes entries such as its size from the list of pages, like in many manuals."""
    open_files = []

    def build(for_all_pages, for_this_page=b""):
        text = b"BT /F1 20 Tf 100 600 Td (Torque 45 Nm) Tj ET"
        open_files.append(pdf_of([
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 %s >>" % for_all_pages,
            b"<< /Type /Page /Parent 2 0 R /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> %s >>"
            % for_this_page,
            b"<< /Length %d >> stream\n%s\nendstream" % (len(text), text),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]))
        return open_files[-1][0]

    yield build
    for pdf in open_files:
        pdf.close()
