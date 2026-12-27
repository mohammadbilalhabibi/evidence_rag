"""Cuts a page into blocks: paragraphs, list items, tables and figures. These are the places to mark.

The text comes from the PDF itself, so its position is exact. A page of a table is also cut into its
rows, because people often mark only the row that answers a question.
"""

import gzip
import json
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium

from .data import Box
from .pdftext import Frame, Piece, join, overlap, pieces
from .regions import (
    Drawing,
    drawings,
    find_regions,
    in_columns,
    is_table,
    middle_inside,
    rows_of,
    running,
    size,
    table_rows,
    upright,
)

BULLET = re.compile("^(?:[•▪■●○◦‣∙▶➢❖✓\uf000-\uf0ff]|o(?= ))")
NUMBERED = re.compile(r"^(?:[-–—]|\(?(?:\d{1,2}|[a-z]|[ivx]{1,4})[.)])(?= |$)")
CAPTION = re.compile(r"^(?:figure|fig\.|table|graph|chart|box|map|diagram)\s+[a-z]?\d[\w.\-]*", re.I)
CONTENTS = re.compile(r"\.{4,}\s*\d*$")       # line of a table of contents: "Introduction ........ 5"


@dataclass
class Block:
    """One place on a page."""

    text: str                                 # for tables: rows on lines, cells separated by " | "
    box: Box                                  # points from the top left corner
    kind: str                                 # text, table or figure
    size: float                               # height of the letters in points
    lines: list[Box]                          # one box per text line or table row


@dataclass
class PageLayout:
    """All blocks of a page in reading order."""

    width: float
    height: float
    blocks: list[Block]
    cut: tuple[float, float] = (0.0, 0.0)      # the visible page begins here on the whole sheet of paper


def around(items: list[Piece]) -> Box:
    """Smallest box around several pieces."""
    return (min(p.box[0] for p in items), min(p.box[1] for p in items),
            max(p.box[2] for p in items), max(p.box[3] for p in items))


# --- tables and figures --------------------------------------------------------------------------------

def region_block(region: Box, items: list[Piece], drawn: list[Drawing]) -> Block | None:
    """A table or figure with the text inside it; None if it is only a coloured box around text."""
    rows, boxes, ruled = table_rows(region, items, drawn)
    table = is_table(region, rows, items, drawn)
    ruled = ruled or in_columns(region, items, drawn)
    ink = sum(size(p.box) for p in items) / size(region)
    if running(items) > 0.6 and not (table and ruled) and ink > 0.25:
        return None
    if not table:
        lines = rows_of(items)
        rows, boxes = [[[p] for p in line] for line in lines], [around(line) for line in lines]
    text = "\n".join(" | ".join(running_text(cell) for cell in row) for row in rows)
    letters = float(np.median([p.size for p in items])) if items else 0.0
    return Block(text, region, "table" if table else "figure", letters, boxes)


# --- text ----------------------------------------------------------------------------------------------

def usual_gap(items: list[Piece]) -> float:
    """Gap between two lines of the same paragraph on this page, as a share of the letter height."""
    gaps = []
    for a, b in zip(items, items[1:]):
        height = b.box[3] - b.box[1]
        if height <= 0:                                            # text that is squeezed flat
            continue
        gap = (b.box[1] - a.box[3]) / height
        if -0.6 < gap < 1.5 and overlap(a.box[0], a.box[2], b.box[0], b.box[2]) > 0.5 \
                and max(a.size, b.size) <= 1.2 * min(a.size, b.size):
            gaps.append(gap)
    return float(np.quantile(gaps, 0.3)) if len(gaps) >= 5 else 0.15


def starts_item(item: Piece, block: list[Piece], box: Box) -> bool:
    """A new list item, caption or line of a table of contents begins with this line."""
    last = block[-1]
    if BULLET.match(item.text) or CONTENTS.search(last.text):
        return True
    in_list = bool(BULLET.match(block[0].text) or NUMBERED.match(block[0].text))
    ended = in_list or last.text[-1] in ".:;,)" or last.box[2] < box[2] - 0.15 * (box[2] - box[0])
    if ended and (NUMBERED.match(item.text) or CAPTION.match(item.text)):
        return True
    hanging = in_list and len(block) > 1 and last.box[0] > block[0].box[0] + 0.5 * item.size
    return hanging and item.box[0] < block[0].box[0] + 0.3 * item.size


def paragraphs(items: list[Piece], extra: float = 0.3, sizes: float = 1.2) -> list[Block]:
    """Joins line pieces that follow each other below or beside each other into paragraphs.

    A gap that is `extra` letter heights wider than the usual gap of the page starts a new one. In the
    14 reports of the HR set the lines of a paragraph differ by less than 0.2 and the gaps between
    paragraphs begin at 0.45.
    """
    usual = min(usual_gap(items), 0.9)
    blocks: list[list[Piece]] = []
    boxes: list[Box] = []
    for item in items:
        height = item.box[3] - item.box[1]
        for i in range(len(blocks) - 1, max(-1, len(blocks) - 4), -1):
            last, box = blocks[i][-1], boxes[i]
            if item.turned != last.turned:
                continue
            beside = overlap(item.box[1], item.box[3], last.box[1], last.box[3]) > 0.6 and \
                0 <= item.box[0] - last.box[2] < 3 * height
            below = overlap(item.box[0], item.box[2], box[0], box[2]) > 0.5 and \
                -0.6 * height < item.box[1] - box[3] < (usual + extra) * height and \
                max(item.size, last.size) <= sizes * max(1e-6, min(item.size, last.size))
            if beside or (below and not starts_item(item, blocks[i], box)):
                blocks[i].append(item)
                boxes[i] = join(box, item.box)
                break
        else:
            blocks.append([item])
            boxes.append(item.box)
    return [Block(running_text(b), box, "text", float(np.median([p.size for p in b])),
                  [around(row) for row in rows_of(b)]) for b, box in zip(blocks, boxes)]


def running_text(items: list[Piece]) -> str:
    """Lines joined to one text; a word that was split at the end of a line is put together."""
    text = items[0].text
    for before, item in zip(items, items[1:]):
        new_line = item.box[0] < before.box[2]
        if new_line and re.search(r"[a-z]-$", text) and re.match(r"[a-z]", item.text):
            text = text[:-1] + item.text
        else:
            text += " " + item.text
    return text


def in_order(blocks: list[Block], found: list[Block]) -> list[Block]:
    """Puts tables and figures behind the last paragraph that stands above them."""
    out = list(blocks)
    for region in sorted(found, key=lambda b: b.box[1]):
        above = [i for i, b in enumerate(out) if b.box[3] <= region.box[1] + 6
                 and overlap(b.box[0], b.box[2], region.box[0], region.box[2]) > 0.3]
        out.insert(max(above) + 1 if above else 0, region)
    return out


def layout(page: pdfium.PdfPage) -> PageLayout:
    """Blocks of one page."""
    frame = Frame(page)
    drawn = drawings(page, frame)
    items = pieces(page, frame, upright(drawn))
    found = []
    for region, inside in find_regions(drawn, frame, items):
        block = region_block(region, [p for p in items if middle_inside(p.box, region)], inside)
        if block:
            items = [p for p in items if not middle_inside(p.box, region)]
            found.append(block)
    return PageLayout(frame.width, frame.height, in_order(paragraphs(items), found), frame.cut)


# --- files --------------------------------------------------------------------------------------------

def save_layouts(path: Path, layouts: list[PageLayout]) -> None:
    """One JSON line per page, compressed."""
    draft = path.with_name(path.name + ".part")
    with gzip.open(draft, "wt", encoding="utf-8") as f:
        for page in layouts:
            f.write(json.dumps(asdict(page), ensure_ascii=False) + "\n")
    draft.replace(path)


def load_layouts(path: Path) -> list[PageLayout]:
    def read() -> Iterator[PageLayout]:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                page = json.loads(line)
                yield PageLayout(page["width"], page["height"],
                                 [Block(b["text"], tuple(b["box"]), b["kind"], b["size"],
                                        [tuple(line) for line in b["lines"]])
                                  for b in page["blocks"]], tuple(page["cut"]))
    return list(read())
