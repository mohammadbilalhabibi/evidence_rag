"""What speaks for a place on a page: words, meaning, matching word pieces, layout.

A page is cut into units: paragraphs, table rows and figures. For a question every unit gets a row of
numbers. The scorer in boxes.py learns from human boxes what these numbers are worth.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .bm25 import BM25, words
from .data import Box
from .late import TokenIndex
from .layout import CAPTION, PageLayout
from .metrics import overlaps
from .pdftext import overlap

NOTE = re.compile(r"^\W*(?:sources?|notes?|legend|\(?\d\)|\*)\b", re.I)
ASKS_NUMBER = re.compile(r"\b(?:how (?:many|much|often|long|high|large)|what (?:share|percentage|proportion|"
                         r"number|rate|value|percent)|percentage|number of|share of|rate of)\b", re.I)
DIGITS = re.compile(r"\D+")
ASKS_PICTURE = re.compile(r"\b(?:figure|chart|graph|table|diagram|map|image|drawing|illustration)\b", re.I)


@dataclass
class Unit:
    """The smallest place that can be marked: a paragraph, one row of a table or a whole figure."""

    text: str
    box: Box
    kind: str                                 # text, row or figure
    block: int                                # number of the block it belongs to
    span: tuple[int, int]                     # position in the text of the page
    size: float                               # height of the letters
    lines: int


def units(page: PageLayout) -> list[Unit]:
    """Cuts the blocks of a page into units; positions refer to pages.page_text."""
    out, at = [], 0
    for number, block in enumerate(page.blocks):
        rows = block.text.split("\n") if block.kind == "table" else []
        if rows and len(rows) == len(block.lines):
            begin = at
            for text, box in zip(rows, block.lines):
                out.append(Unit(text, box, "row", number, (begin, begin + len(text)), block.size, 1))
                begin += len(text) + 1
        else:
            kind = "text" if block.kind == "text" else "figure"
            out.append(Unit(block.text, block.box, kind, number, (at, at + len(block.text)), block.size,
                            max(1, len(block.lines))))
        at += len(block.text) + 1
    return out


def groups(page: PageLayout) -> list[int]:
    """Which block belongs to which table or figure: its caption above and its notes below.

    People often draw one box around all of them.
    """
    out = list(range(len(page.blocks)))
    for i, main in enumerate(page.blocks):
        if main.kind == "text":
            continue
        x0, y0, x1, y1 = main.box
        for _ in range(2):                                         # title and subtitle, note and source
            for j, other in enumerate(page.blocks):
                if other.kind != "text" or out[j] != j or overlap(x0, x1, other.box[0], other.box[2]) < 0.5:
                    continue
                above, below = y0 - other.box[3], other.box[1] - y1
                if (-6 < above < 26 and (CAPTION.match(other.text) or len(other.lines) <= 2)) or \
                        (-6 < below < 20 and NOTE.match(other.text)):
                    out[j] = i
                    y0, y1 = min(y0, other.box[1]), max(y1, other.box[3])
    return out


class UnitIndex:
    """Units of all pages of a collection with their word statistics."""

    def __init__(self, layouts: Sequence[PageLayout]):
        self.layouts = layouts
        self.units = [units(page) for page in layouts]
        self.groups = [groups(page) for page in layouts]
        self.starts = np.concatenate([[0], np.cumsum([len(u) for u in self.units])])
        self.with_text = np.array([any(b.text.strip() for b in page.blocks) for page in layouts], bool)
        texts = [u.text for page in self.units for u in page]
        self.words = BM25(texts)
        self.vocabulary = [frozenset(words(t)) for t in texts]
        self.pages = BM25(["\n".join(u.text for u in page) for page in self.units])
        self._shapes: dict[int, dict[str, np.ndarray]] = {}

    def shape(self, page: int) -> dict[str, np.ndarray]:
        """Layout signals of a page, computed when they are needed for the first time."""
        if page not in self._shapes:
            self._shapes[page] = layout_signals(self.layouts[page], self.units[page])
        return self._shapes[page]

    def word_signals(self, question: str, page: int, statistics: BM25 | None = None) -> dict[str, np.ndarray]:
        """BM25 of every unit and the share of the question's rare words that occur in it.

        How rare a word is, is counted over pages. `statistics` replaces the counts of the whole
        collection if some documents must not be known.
        """
        part = slice(self.starts[page], self.starts[page + 1])
        stems = set(words(question))
        weight = {w: (statistics or self.pages).weight(w) for w in stems}
        total = sum(weight.values()) or 1.0
        cover = [sum(weight[w] for w in stems & have) / total for have in self.vocabulary[part]]
        return {"bm25": self.words.scores(question, weight.get)[part] / total, "cover": np.array(cover)}


def late_signals(question: np.ndarray, vectors: np.ndarray, spans: np.ndarray,
                 page: Sequence[Unit]) -> dict[str, np.ndarray]:
    """Late interaction inside a page: how well, and how exclusively, does each unit match?

    `late` is the mean over the question's word pieces of their best match in the unit. `late_share` is
    the share of word pieces whose best match on the whole page lies in the unit.
    """
    starts = np.array([u.span[0] for u in page])
    late, share, sharp = (np.zeros(len(page)) for _ in range(3))
    keep = spans[:, 1] > spans[:, 0]
    if not keep.any() or len(question) == 0:
        return {"late": late, "late_share": share, "late_sharp": sharp}
    match = question @ vectors[keep].T
    owner = np.searchsorted(starts, spans[keep, 0], side="right") - 1
    best = np.full((len(question), len(page)), match.min())
    first = np.flatnonzero(np.r_[True, np.diff(owner) > 0])
    best[:, owner[first]] = np.maximum.reduceat(match, first, axis=1)
    contrast = best.max(axis=1) - best.mean(axis=1)        # word pieces that fit everywhere say little
    contrast /= contrast.sum() + 1e-9
    return {"late": best.mean(axis=0), "late_sharp": contrast @ best,
            "late_share": np.bincount(owner[match.argmax(axis=1)], minlength=len(page)) / len(question)}


def image_signals(question: np.ndarray, vectors: np.ndarray, area: np.ndarray, width: float, height: float,
                  page: Sequence[Unit]) -> dict[str, np.ndarray]:
    """The same three numbers from the picture of the page (heat map).

    `area` has the place of every image vector as a share of the page. A vector belongs to a unit if
    at least half of the smaller one of both lies in the other.
    """
    match = question @ vectors.T
    box = np.array([u.box for u in page], float) / (width, height, width, height)
    x0, y0, x1, y1 = area.T
    wide = np.minimum(x1, box[:, 2:3]) - np.maximum(x0, box[:, 0:1])
    high = np.minimum(y1, box[:, 3:4]) - np.maximum(y0, box[:, 1:2])
    shared = np.clip(wide, 0, None) * np.clip(high, 0, None)
    unit_size = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
    inside = shared >= 0.5 * np.minimum((x1 - x0) * (y1 - y0), unit_size[:, None])
    best = np.full((len(question), len(page)), match.min())
    for i, cells in enumerate(inside):
        if cells.any():
            best[:, i] = match[:, cells].max(axis=1)
    contrast = best.max(axis=1) - best.mean(axis=1)
    contrast /= contrast.sum() + 1e-9
    winner = inside[:, match.argmax(axis=1)]                     # units that hold the best place of a word
    return {"image": best.mean(axis=0), "image_sharp": contrast @ best,
            "image_share": (winner / np.maximum(1, winner.sum(axis=0))).mean(axis=1)}


def layout_signals(page: PageLayout, items: Sequence[Unit]) -> dict[str, np.ndarray]:
    """Kind, size and position of every unit; the same for every question."""
    width, height = page.width, page.height
    box = np.array([u.box for u in items], float).reshape(-1, 4)
    letters = np.array([len(u.text) for u in items], float)
    digits = np.array([len(DIGITS.sub("", u.text)) for u in items], float)
    body = np.median(np.repeat([u.size for u in items], np.maximum(1, letters / 50).astype(int)))
    return {
        "is_row": np.array([u.kind == "row" for u in items], float),
        "is_figure": np.array([u.kind == "figure" for u in items], float),
        "is_caption": np.array([bool(CAPTION.match(u.text)) for u in items], float),
        "is_note": np.array([bool(NOTE.match(u.text)) for u in items], float),
        "area": (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1]) / (width * height),
        "wide": (box[:, 2] - box[:, 0]) / width,
        "high": (box[:, 3] - box[:, 1]) / height,
        "x": (box[:, 0] + box[:, 2]) / 2 / width,
        "y": (box[:, 1] + box[:, 3]) / 2 / height,
        "letters": np.log1p(letters),
        "lines": np.log1p([u.lines for u in items]),
        "digits": digits / np.maximum(1, letters),
        "letter_size": np.array([u.size for u in items]) / max(1.0, body),
        "units": np.full(len(items), float(len(items))),
    }


def question_signals(question: str, number: int) -> dict[str, np.ndarray]:
    """Does the question ask for a number or for a picture? The same value for every unit."""
    return {"asks_number": np.full(number, float(bool(ASKS_NUMBER.search(question)))),
            "asks_picture": np.full(number, float(bool(ASKS_PICTURE.search(question))))}


def headings(items: Sequence[Unit]) -> np.ndarray:
    """True for short lines without a full stop that are larger than the text or stand alone."""
    letters = np.array([len(u.text) for u in items])
    body = np.median(np.repeat([u.size for u in items], np.maximum(1, letters // 50)))
    return np.array([u.kind == "text" and u.lines <= 3 and 0 < len(u.text) < 200
                     and (u.size > 1.08 * body or len(u.text) < 60)
                     and not u.text.rstrip().endswith((".", ";", ",")) for u in items], bool)


def with_context(signals: dict[str, np.ndarray], items: Sequence[Unit], group: np.ndarray,
                 match: Sequence[str]) -> dict[str, np.ndarray]:
    """People mark places and not single units, so every match signal is also looked at in context.

    max: best value of the page; gap, rank, step, far: distance to that best unit in value, order,
    units and height; near, smooth: the neighbours; group: the best value in the same table or figure
    with its caption; heading: the value of the last heading above.
    """
    out, n, place = dict(signals), len(items), np.arange(len(items))
    middle = np.array([(u.box[1] + u.box[3]) / 2 for u in items])
    title = headings(items)
    above = np.maximum.accumulate(np.where(title, place, -1))
    above = np.r_[-1, above[:-1]]                                  # a heading looks at the one before it
    out["is_heading"] = title.astype(float)
    out["below_heading"] = np.where(above >= 0, np.minimum(place - above, 30), 30).astype(float)
    for name in match:
        value = np.asarray(signals[name], float)
        best = int(value.argmax())
        out[f"{name}_max"] = np.full(n, value[best])
        out[f"{name}_gap"] = value[best] - value
        out[f"{name}_rank"] = np.argsort(np.argsort(-value, kind="stable")) / n
        out[f"{name}_step"] = np.clip(place - best, -12, 12).astype(float)
        out[f"{name}_far"] = (middle - middle[best]) / max(1.0, middle.max())
        wide = np.pad(value, 2, mode="edge")
        out[f"{name}_near"] = np.maximum(wide[1:-3], wide[3:-1])
        out[f"{name}_smooth"] = np.convolve(wide, (0.1, 0.2, 0.4, 0.2, 0.1), "valid")
        top = np.full(group.max() + 1, -np.inf)
        np.maximum.at(top, group, value)
        out[f"{name}_group"] = top[group]
        out[f"{name}_heading"] = np.where(above >= 0, value[above], 0.0)
    return out


def covered(items: Sequence[Unit], zones: dict[int, list[Box]]) -> np.ndarray:
    """Share of every unit that people marked, averaged over the annotators of the page."""
    out = np.zeros(len(items))
    for zone in zones.values():
        out += overlaps([u.box for u in items], zone)
    size = np.array([(u.box[2] - u.box[0]) * (u.box[3] - u.box[1]) for u in items])
    return out / np.maximum(size, 1e-9) / max(1, len(zones))


def page_signals(index: UnitIndex, page: int, question: str, question_vectors: np.ndarray | None = None,
                 tokens: TokenIndex | None = None, extra: dict[str, np.ndarray] | None = None,
                 statistics: BM25 | None = None) -> dict[str, np.ndarray]:
    """All numbers for one question and one page; `extra` holds signals of other models."""
    items = index.units[page]
    signals = index.word_signals(question, page, statistics)
    if tokens is not None and question_vectors is not None:
        signals |= late_signals(question_vectors, *tokens.page(page), items)
    signals |= extra or {}
    match = [name for name in signals]
    signals |= index.shape(page) | question_signals(question, len(items))
    group = np.array([index.groups[page][u.block] for u in items])
    return with_context(signals, items, group, match)
