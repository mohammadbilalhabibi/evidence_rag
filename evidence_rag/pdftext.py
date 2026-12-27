"""Text with positions from a PDF page: characters -> words -> line pieces.

All boxes use PDF points (1/72 inch) with the origin at the top left of the page as you see it.
pdfium counts from the bottom left and ignores the page rotation, so `Frame` converts.
"""

import ctypes
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

import pypdfium2 as pdfium
import pypdfium2.raw as raw

from .data import Box

SPACES = {0, 9, 10, 13, 32, 160, 0x2002, 0x2003, 0x2009, 0x200B, 0xFEFF, 0xFFFE, 0xFFFF}
HYPHENS = {0x02, 0xAD}                        # pdfium marks a hyphen at the end of a line with 0x02


@dataclass
class Piece:
    """A piece of one text line: words that stand next to each other without a wide gap."""

    text: str
    box: Box
    size: float                               # height of the letters in points
    turned: bool = False                      # text that runs up or down the page


def sheet(page: pdfium.PdfPage) -> Box:
    """The whole sheet of paper, also if the PDF names its size only once for all pages.

    pdfium does not look the size up for the page then. But the visible part never leaves the sheet, so a
    huge visible part shows it.
    """
    own = page.get_mediabox(fallback_ok=False)
    if own:
        return own
    visible = page.get_bbox()
    page.set_cropbox(-1e5, -1e5, 1e5, 1e5)
    paper = page.get_bbox()
    page.set_cropbox(*visible)
    return paper


class Frame:
    """Converts pdfium coordinates into points from the top left corner of the visible page."""

    def __init__(self, page: pdfium.PdfPage):
        # the visible part; it also knows page sizes that a PDF only names once for all pages
        self.x0, self.y0, self.x1, self.y1 = page.get_bbox()
        self.rotation = page.get_rotation()
        self.width, self.height = self.x1 - self.x0, self.y1 - self.y0
        if self.rotation in (90, 270):
            self.width, self.height = self.height, self.width
        left, top, _, _ = self.box(*sheet(page))
        self.cut = (max(0.0, -left), max(0.0, -top))    # what is cut off the paper on the left and above

    def point(self, x: float, y: float) -> tuple[float, float]:
        if self.rotation == 90:
            return y - self.y0, x - self.x0
        if self.rotation == 180:
            return self.x1 - x, y - self.y0
        if self.rotation == 270:
            return self.y1 - y, self.x1 - x
        return x - self.x0, self.y1 - y

    def box(self, left: float, bottom: float, right: float, top: float) -> Box:
        (ax, ay), (bx, by) = self.point(left, bottom), self.point(right, top)
        return min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)


def to_page(item: pdfium.PdfObject, box: Box) -> Box:
    """A box in the coordinates of the page; objects inside a form have a system of their own."""
    corners = [(box[0], box[1]), (box[2], box[1]), (box[0], box[3]), (box[2], box[3])]
    parent = item.container
    while parent is not None:
        matrix = parent.get_matrix()
        corners = [matrix.on_point(x, y) for x, y in corners]
        parent = parent.container
    xs, ys = [c[0] for c in corners], [c[1] for c in corners]
    return min(xs), min(ys), max(xs), max(ys)


def window(item: pdfium.PdfObject) -> Box | None:
    """The part of the page in which an object is visible (its clip path); None = everywhere.

    A PDF often holds more than you see. A figure cut out of another document still contains the
    text around it, which would otherwise be found and marked at an empty place.
    """
    area, step = None, item
    while step is not None:
        clip = raw.FPDFPageObj_GetClipPath(step)
        for k in range(max(0, raw.FPDFClipPath_CountPaths(clip)) if clip else 0):
            points = []
            for n in range(raw.FPDFClipPath_CountPathSegments(clip, k)):
                x, y = ctypes.c_float(), ctypes.c_float()
                raw.FPDFPathSegment_GetPoint(raw.FPDFClipPath_GetPathSegment(clip, k, n), x, y)
                points.append((x.value, y.value))
            if points:
                xs, ys = [p[0] for p in points], [p[1] for p in points]
                box = to_page(step, (min(xs), min(ys), max(xs), max(ys)))
                area = box if area is None else common(area, box)
        step = step.container
    return area


def common(a: Box, b: Box) -> Box:
    """Part that two boxes share; it is empty (x1 < x0 or y1 < y0) if they do not touch."""
    return max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])


def address(item) -> int:
    return ctypes.cast(item, ctypes.c_void_p).value or 0


def characters(page: pdfium.PdfPage, frame: Frame) -> list[tuple[int, Box | None]]:
    """Unicode number and box of every visible character in the order of the PDF; spaces have no box.

    The font size that pdfium reports is not used: it ignores the scaling of the text and is 1.0 in
    many documents. The height of the box is the reliable size.
    """
    text = page.get_textpage()
    get_unicode, get_box = raw.FPDFText_GetUnicode, raw.FPDFText_GetLooseCharBox
    get_tight, get_object = raw.FPDFText_GetCharBox, raw.FPDFText_GetTextObject
    windows = {}
    for item in page.get_objects(filter=[raw.FPDF_PAGEOBJ_TEXT], max_depth=8):
        area = window(item)
        if area is not None:
            windows[address(item.raw)] = area
    rect, d = raw.FS_RECTF(), [ctypes.c_double() for _ in range(4)]
    out = []
    for i in range(text.count_chars()):
        code = get_unicode(text, i)
        if code in SPACES:
            out.append((code, None))
            continue
        ok = get_box(text, i, rect)
        left, bottom, right, top = rect.left, rect.bottom, rect.right, rect.top
        if not ok or right - left <= 0 or top - bottom <= 0:
            if not get_tight(text, i, d[0], d[1], d[2], d[3]):
                continue
            left, right, bottom, top = (v.value for v in d)
        area = windows.get(address(get_object(text, i))) if windows else None
        if area and not (area[0] - 1 <= (left + right) / 2 <= area[2] + 1
                         and area[1] - 1 <= (bottom + top) / 2 <= area[3] + 1):
            continue
        box = frame.box(left, bottom, right, top)
        if not (-1 <= (box[0] + box[2]) / 2 <= frame.width + 1
                and -1 <= (box[1] + box[3]) / 2 <= frame.height + 1):
            continue                                               # outside of the visible page
        out.append((45 if code in HYPHENS else code, box))
    text.close()
    return out


def readable(text: str) -> str:
    """Joins the halves of characters above U+FFFF and writes letter shapes (fi, italic x) as letters."""
    text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    return re.sub("[\ufb00-\ufb06\U0001d400-\U0001d7ff]",
                  lambda m: unicodedata.normalize("NFKC", m[0]), text)


def join(a: Box, b: Box) -> Box:
    """Smallest box around two boxes."""
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    """Overlap of two intervals as a share of the shorter one (0 to 1)."""
    short = min(a1 - a0, b1 - b0)
    return max(0.0, min(a1, b1) - max(a0, b0)) / short if short > 0 else 0.0


def pieces(page: pdfium.PdfPage, frame: Frame, walls: Sequence[Box] = (), gap: float = 1.6) -> list[Piece]:
    """Line pieces of a page. A gap wider than `gap` letter heights starts a new piece.

    A drawn vertical line between two words (`walls`) does so as well: it separates cells of a table.
    The order of the PDF is kept, because it is nearly always the reading order. A character
    continues the current piece if it is on the same line and directly behind it.
    """
    out: list[Piece] = []
    letters, box, space, down = [], None, False, False
    before = None                             # box of the character before this one

    def close() -> None:
        nonlocal letters, box
        line = readable("".join(letters)).strip()
        if line and box is not None:
            out.append(Piece(line, box, box[2] - box[0] if down else box[3] - box[1], down))
        letters, box = [], None

    for code, here in characters(page, frame):
        if here is None:
            space = True
            continue
        if box is not None and here == before:            # "Th" or "fi" drawn as one letter shape
            letters.append(chr(code))
            continue
        before = here
        if box is not None:
            height = max(4.0, min(box[3] - box[1], here[3] - here[1], 40.0))
            same_line = overlap(box[1], box[3], here[1], here[3]) > 0.5
            step = here[0] - box[2]
            wall = (space or step > 0.3 * height) and any(
                box[2] - 1 <= (w[0] + w[2]) / 2 <= here[0] + 1 and w[1] < (here[1] + here[3]) / 2 < w[3]
                for w in walls)
            if not down and same_line and -0.6 * height <= step <= gap * height and not wall:
                if (space or step > 0.3 * height) and letters[-1] != " ":
                    letters.append(" ")
                letters.append(chr(code))
                box, space = join(box, here), False
                continue
            # text that runs up or down: the next letter is above or below, in the same column
            width = max(4.0, here[2] - here[0])
            column = overlap(box[0], box[2], here[0], here[2]) > 0.8
            up_down = max(here[1] - box[3], box[1] - here[3])
            if column and not space and not same_line and abs(up_down) < 0.35 * width \
                    and (down or len(letters) == 1):
                letters.append(chr(code))
                box, down = join(box, here), True
                continue
            if down and column and space and abs(up_down) < width:
                letters += [" ", chr(code)]
                box, space = join(box, here), False
                continue
        close()
        letters, box, space, down = [chr(code)], here, False, False
    close()
    return out
