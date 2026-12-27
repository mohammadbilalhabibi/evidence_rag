"""Finds tables and figures on a page with its drawn lines, bars and images. No model is needed."""

import ctypes
import math
from dataclasses import dataclass

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as raw
from scipy.ndimage import label

from .data import Box
from .pdftext import Frame, Piece, common, join, overlap, to_page, window

CELL = 4.0                                    # points per cell of the grid that joins drawn objects


Color = tuple[int, int, int]


@dataclass
class Drawing:
    """Box of one visible drawn object: a line, a filled shape or an image."""

    box: Box
    image: bool = False
    color: Color | None = None


def visible_color(item: pdfium.PdfObject) -> Color | None:
    """Color of a drawn shape; None for white and fully transparent shapes.

    Word processors put white shapes behind text. Nobody sees them, so they must not count.
    """
    fill, stroke = ctypes.c_int(), ctypes.c_int()
    if not raw.FPDFPath_GetDrawMode(item, fill, stroke):
        return 0, 0, 0
    for used, get in ((fill.value, raw.FPDFPageObj_GetFillColor),
                      (stroke.value, raw.FPDFPageObj_GetStrokeColor)):
        values = [ctypes.c_uint() for _ in range(4)]
        if used and get(item, *values):
            red, green, blue, alpha = (v.value for v in values)
            if alpha > 8 and min(red, green, blue) < 248:
                return red, green, blue
    return None


def line_box(item: pdfium.PdfObject, most: int = 5000) -> Box | None:
    """Box of a path that is drawn as a line; None if it is only filled or has too many points.

    A line is only thick across its direction. PDFium adds half of the thickness on all sides, and that
    is far too much if a program draws the edge of a table as a very short and very thick line.
    """
    fill, stroke, cap = ctypes.c_int(), ctypes.c_int(), raw.FPDFPageObj_GetLineCap(item)
    count = raw.FPDFPath_CountSegments(item)
    if not raw.FPDFPath_GetDrawMode(item, fill, stroke) or not stroke.value or not 0 < count <= most:
        return None
    thick = ctypes.c_float()
    raw.FPDFPageObj_GetStrokeWidth(item, thick)
    points, first, last, half = [], None, None, thick.value / 2
    for n in range(count):
        segment, x, y = raw.FPDFPath_GetPathSegment(item, n), ctypes.c_float(), ctypes.c_float()
        raw.FPDFPathSegment_GetPoint(segment, x, y)
        here, kind = (x.value, y.value), raw.FPDFPathSegment_GetType(segment)
        lines = [(last, here)] if kind != raw.FPDF_SEGMENT_MOVETO and last else []
        if kind == raw.FPDF_SEGMENT_MOVETO:
            first = here
        elif raw.FPDFPathSegment_GetClose(segment) and first:
            lines.append((here, first))
        points.append(here)
        for (x0, y0), (x1, y1) in lines:
            length = math.hypot(x1 - x0, y1 - y0)
            if length:
                right, up = (x1 - x0) / length * half, (y1 - y0) / length * half
                ends = (right, up) if cap else (0.0, 0.0)          # round and square ends stand out
                points += [(x + sign * ends[0] + side * up, y + sign * ends[1] - side * right)
                           for x, y, sign in ((x0, y0, -1), (x1, y1, 1)) for side in (-1, 1)]
        last = here
    matrix = item.get_matrix()
    corners = [matrix.on_point(x, y) for x, y in points]
    return (min(c[0] for c in corners), min(c[1] for c in corners),
            max(c[0] for c in corners), max(c[1] for c in corners))


def drawings(page: pdfium.PdfPage, frame: Frame) -> list[Drawing]:
    """All visible drawn objects of a page, cut to the part that can be seen."""
    out = []
    wanted = [raw.FPDF_PAGEOBJ_PATH, raw.FPDF_PAGEOBJ_IMAGE, raw.FPDF_PAGEOBJ_SHADING]
    for item in page.get_objects(filter=wanted, max_depth=6):
        color = visible_color(item) if item.type == raw.FPDF_PAGEOBJ_PATH else None
        if item.type == raw.FPDF_PAGEOBJ_PATH and color is None:
            continue
        try:
            line = line_box(item) if item.type == raw.FPDF_PAGEOBJ_PATH else None
            box = to_page(item, line or item.get_bounds())
        except pdfium.PdfiumError:
            continue
        area = window(item)
        if area:
            box = common(box, area)
            if box[2] < box[0] or box[3] < box[1]:
                continue
        box = common(frame.box(*box), (0.0, 0.0, frame.width, frame.height))
        if box[2] >= box[0] and box[3] >= box[1]:
            out.append(Drawing(box, item.type == raw.FPDF_PAGEOBJ_IMAGE, color))
    return out


def size(box: Box) -> float:
    """Area of a box; 0 if it is empty."""
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def regions(drawn: list[Drawing], width: float, height: float, background: bool = True) -> list[Box]:
    """Joins drawn objects that nearly touch into regions of at least 1 % of the page.

    Shapes that fill the page are its background. An image that fills the page is only a background if
    `background` says so; otherwise it is the content, for example a drawing on a page of its own.
    """
    rows, cols = int(height / CELL) + 2, int(width / CELL) + 2
    grid = np.zeros((rows, cols), bool)
    used = [d.box for d in drawn if size(d.box) <= 0.7 * width * height or (d.image and not background)]
    for x0, y0, x1, y1 in used:
        grid[max(0, int(y0 / CELL) - 1):int(y1 / CELL) + 2,
             max(0, int(x0 / CELL) - 1):int(x1 / CELL) + 2] = True
    names = label(grid, np.ones((3, 3)))[0]
    found: dict[int, Box] = {}
    for box in used:
        name = names[int((box[1] + box[3]) / 2 / CELL), int((box[0] + box[2]) / 2 / CELL)]
        found[name] = join(found[name], box) if name in found else box
    return [box for box in merge_overlapping(list(found.values()))
            if size(box) > 0.01 * width * height and box[2] - box[0] > 40 and box[3] - box[1] > 24]


def merge_overlapping(boxes: list[Box]) -> list[Box]:
    """Joins boxes until no two of them overlap."""
    boxes, changed = list(boxes), True
    while changed:
        changed = False
        kept: list[Box] = []
        for box in boxes:
            for i, other in enumerate(kept):
                if min(box[2], other[2]) > max(box[0], other[0]) and \
                        min(box[3], other[3]) > max(box[1], other[1]):
                    kept[i], changed = join(box, other), True
                    break
            else:
                kept.append(box)
        boxes = kept
    return boxes


def middle_inside(box: Box, region: Box) -> bool:
    """The middle of a box lies in the region."""
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return region[0] <= x <= region[2] and region[1] <= y <= region[3]


def running(items: list[Piece]) -> float:
    """Share of the letters that stand in lines of five or more words: high in text, low in charts."""
    letters = sum(len(p.text) for p in items)
    return sum(len(p.text) for p in items if len(p.text.split()) >= 5) / max(1, letters)


def is_frame(box: Box, region: Box) -> bool:
    """A shape that covers the whole region, or a line along one of its edges."""
    if size(box) > 0.8 * size(region):
        return True
    wide = box[2] - box[0] > 0.8 * (region[2] - region[0]) and box[3] - box[1] < 3
    high = box[3] - box[1] > 0.8 * (region[3] - region[1]) and box[2] - box[0] < 3
    return (wide and min(box[1] - region[1], region[3] - box[3]) < 3) or \
        (high and min(box[0] - region[0], region[2] - box[2]) < 3)


def open_frames(region: Box, drawn: list[Drawing], items: list[Piece], width: float, height: float,
                depth: int = 3) -> list[Box]:
    """A coloured box around running text is not a figure; only what is drawn inside it can be one.

    A table with lines between its columns stays whole: its outer lines look like such a box as well.
    """
    here = [d for d in drawn if middle_inside(d.box, region)]
    inside = [p for p in items if middle_inside(p.box, region)]
    if in_columns(region, inside, here):
        return [region]
    inner = [d for d in here if d.image or not is_frame(d.box, region)]
    if depth == 0 or len(inner) == len(here):
        return [region]
    parts = regions(inner, width, height)
    around = [p for p in inside if not any(middle_inside(p.box, part) for part in parts)]
    if running(around) < 0.6 or sum(len(p.text) for p in around) < 200:
        return [region]
    return [box for part in parts for box in open_frames(part, drawn, items, width, height, depth - 1)]


def grow(region: Box, items: list[Piece], reach: float = 16.0) -> Box:
    """Takes in short texts right next to a drawing: axis numbers, legends, column headings."""
    short = [p.box for p in items if p.box[2] - p.box[0] < 0.3 * (region[2] - region[0])]
    for _ in range(4):
        near = [b for b in short if b[0] < region[2] + reach and b[2] > region[0] - reach
                and b[1] < region[3] + reach and b[3] > region[1] - reach]
        bigger = region
        for box in near:
            bigger = join(bigger, box)
        if bigger == region:
            break
        region, short = bigger, [b for b in short if b not in near]
    return region


def find_regions(drawn: list[Drawing], frame: Frame,
                 items: list[Piece]) -> list[tuple[Box, list[Drawing]]]:
    """Places that may be tables or figures, each with the drawn objects inside it."""
    much_text = running(items) >= 0.6 and sum(len(p.text) for p in items) >= 200
    opened = [box for region in regions(drawn, frame.width, frame.height, background=much_text)
              for box in open_frames(region, drawn, items, frame.width, frame.height)]
    return [(box, [d for d in drawn if middle_inside(d.box, box)])
            for box in merge_overlapping([grow(r, items) for r in opened])]


# --- rows and cells of a table -----------------------------------------------------------------------

def stacked(drawn: list[Drawing]) -> list[Drawing]:
    """Joins shapes of one color that stand directly on each other.

    Word processors color a table cell line by line; these stripes are not separate rows.
    """
    out: list[Drawing] = []
    for d in sorted(drawn, key=lambda d: (d.color or (0, 0, 0), round(d.box[0]), round(d.box[2]), d.box[1])):
        last = out[-1] if out else None
        if last and not d.image and d.color == last.color and abs(d.box[0] - last.box[0]) < 1.5 \
                and abs(d.box[2] - last.box[2]) < 1.5 and abs(d.box[1] - last.box[3]) < 0.25:
            out[-1] = Drawing(join(last.box, d.box), False, d.color)
        else:
            out.append(d)
    return out


def separators(region: Box, drawn: list[Drawing]) -> list[float]:
    """Heights at which a line, or the edges of filled cells, cross most of the region."""
    width = region[2] - region[0]
    edges = []
    for d in stacked(drawn):
        x0, y0, x1, y1 = common(d.box, region)
        if d.image or x1 - x0 < 0.02 * width or y1 < y0:
            continue
        if y1 - y0 < 3:
            edges.append(((y0 + y1) / 2, x0, x1))
        elif y1 - y0 < 0.7 * (region[3] - region[1]):
            edges += [(y0, x0, x1), (y1, x0, x1)]
    edges.sort()
    out, start = [], 0
    for i in range(1, len(edges) + 1):
        if i == len(edges) or edges[i][0] - edges[i - 1][0] > 1.5:
            covered, right = 0.0, region[0]
            for _, x0, x1 in sorted(edges[start:i], key=lambda e: e[1]):
                covered += max(0.0, x1 - max(x0, right))
                right = max(right, x1)
            if covered > 0.6 * width:
                out.append(float(np.mean([e[0] for e in edges[start:i]])))
            start = i
    return out


def upright(drawn: list[Drawing]) -> list[Box]:
    """The vertical lines among the drawn objects."""
    return [d.box for d in drawn if not d.image and d.box[2] - d.box[0] < 3 < d.box[3] - d.box[1]]


def dividers(region: Box, drawn: list[Drawing]) -> list[float]:
    """Places of the lines between columns: they run down most of the region, but not along its edge."""
    lines = sorted(((d.box[0] + d.box[2]) / 2, d.box[1], d.box[3]) for d in drawn
                   if not d.image and d.box[2] - d.box[0] < 3)       # also the short parts of a line
    out, start = [], 0
    for i in range(1, len(lines) + 1):
        if i == len(lines) or lines[i][0] - lines[i - 1][0] > 1.5:
            covered, end = 0.0, region[1]
            for _, y0, y1 in sorted(lines[start:i], key=lambda e: e[1]):
                covered += max(0.0, y1 - max(y0, end))
                end = max(end, y1)
            x = float(np.mean([e[0] for e in lines[start:i]]))
            if covered > 0.6 * (region[3] - region[1]) and region[0] + 6 < x < region[2] - 6:
                out.append(x)
            start = i
    return out


def rows_of(items: list[Piece]) -> list[list[Piece]]:
    """Pieces that stand on the same line, from left to right."""
    rows: list[list[Piece]] = []
    for item in sorted(items, key=lambda p: ((p.box[1] + p.box[3]) / 2, p.box[0])):
        middle = (item.box[1] + item.box[3]) / 2
        if rows and rows[-1][0].box[1] <= middle <= rows[-1][0].box[3]:
            rows[-1].append(item)
        else:
            rows.append([item])
    return [sorted(row, key=lambda p: p.box[0]) for row in rows]


def cells_of(items: list[Piece]) -> list[list[Piece]]:
    """Groups the pieces of one table row into cells; a cell can have several lines."""
    cells: list[tuple[Box, list[Piece]]] = []
    for item in sorted(items, key=lambda p: p.box[0]):
        for i, (box, cell) in enumerate(cells):
            if overlap(box[0], box[2], item.box[0], item.box[2]) > 0.3:
                cells[i] = (join(box, item.box), [*cell, item])
                break
        else:
            cells.append((item.box, [item]))
    return [sorted(cell, key=lambda p: (p.box[1], p.box[0])) for _, cell in cells]


def table_rows(region: Box, items: list[Piece], drawn: list[Drawing]) \
        -> tuple[list[list[list[Piece]]], list[Box], bool]:
    """Rows (each a list of cells) with their boxes, and whether drawn lines separate them.

    If lines or coloured stripes separate the rows, a row may have several text lines. Without
    them every text line is a row.
    """
    x0, y0, x1, y1 = region
    lines = rows_of(items)
    marks = [y0, *(y for y in separators(region, drawn) if y0 + 3 < y < y1 - 3), y1]
    bands = [(a, b, [p for p in items if a <= (p.box[1] + p.box[3]) / 2 < b])
             for a, b in zip(marks, marks[1:])]
    bands = [band for band in bands if band[2]]
    most = max((len(rows_of(inside)) for _, _, inside in bands), default=0)
    if len(bands) >= 3 and most <= max(3, 0.6 * len(lines)):
        return [cells_of(inside) for _, _, inside in bands], [(x0, a, x1, b) for a, b, _ in bands], True
    tops = [min(p.box[1] for p in row) for row in lines]
    ends = [max(p.box[3] for p in row) for row in lines]
    cuts = [y0, *((ends[i] + tops[i + 1]) / 2 for i in range(len(lines) - 1)), y1]
    cuts[0] = max(y0, tops[0] - 0.5 * (ends[0] - tops[0])) if lines else y0
    if lines:
        cuts[-1] = min(y1, ends[-1] + 0.5 * (ends[-1] - tops[-1]))
    rows: list[list[list[Piece]]] = []
    boxes: list[Box] = []
    top = cuts[0]
    for row, end in zip(lines, cuts[1:]):
        if rows and end - top < 2:                         # lines that overlap (chart labels) are one row
            rows[-1] += [[p] for p in row]
            continue
        rows.append([[p] for p in row])
        boxes.append((x0, top, x1, max(end, top + 2)))
        top = boxes[-1][3]
    return rows, boxes, False


def in_columns(region: Box, items: list[Piece], drawn: list[Drawing]) -> bool:
    """Lines stand between columns of text.

    At least two text lines go on behind such a line, the text does not run across it, and there is more
    text than in a chart. The limits were chosen on the HR reports, where charts have lines as well.
    """
    if sum(size(p.box) for p in items) <= 0.15 * size(region):
        return False
    rows = rows_of(items)
    lines = [x for x in dividers(region, drawn) if sum(
        any(p.box[2] <= x + 2 for p in row) and any(p.box[0] >= x - 2 for p in row) for row in rows) >= 2]
    crossed = [p for p in items if any(p.box[0] + 2 < x < p.box[2] - 2 for x in lines)]
    return bool(lines) and len(crossed) <= 0.1 * len(items)


def is_table(region: Box, rows: list[list[list[Piece]]], items: list[Piece], drawn: list[Drawing]) -> bool:
    """At least three rows, and most of them use the columns or lines stand between the columns.

    The limits were chosen on the HR reports.
    """
    if len(rows) >= 3 and in_columns(region, items, drawn):
        return True
    cells = np.array([len(row) for row in rows] or [0])
    columns = float(np.quantile(cells, 0.8))
    filled = float(np.mean(cells >= max(2, 0.6 * columns)))        # share of rows that use the columns
    ink = sum(size(p.box) for p in items) / size(region)
    return len(rows) >= 3 and filled >= 0.5 and filled + 4 * ink >= 0.9 and (columns >= 3 or ink > 0.2)
