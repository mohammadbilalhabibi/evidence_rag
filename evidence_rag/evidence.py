"""Looks for the proof on one page: collects the signals of all units, chooses units, draws boxes."""

import math
from dataclasses import dataclass, field

import numpy as np

from .bm25 import BM25, words
from .boxes import BoxScorer, Mark, choose, matrix, merge
from .late import TokenIndex
from .layout import CAPTION
from .settings import LABEL_DPI
from .signals import UnitIndex, image_signals, page_signals
from .vision import places, plan


@dataclass
class Asked:
    """One question in the forms that the methods need."""

    text: str                                 # as it was asked, German or English
    english: str                              # translated if needed; for BM25 and the English models
    words: np.ndarray                         # vectors of the English text (ColBERT)
    image: np.ndarray | None = None           # vectors of the English text (image model)


@dataclass
class Found:
    """The evidence on one page."""

    page: int
    shares: np.ndarray                        # expected marked share of every unit
    chosen: np.ndarray                        # numbers of the chosen units
    marks: list[Mark]                         # the boxes with their units
    summary: dict[str, float] = field(default_factory=dict)        # the page in a few numbers


class PagePictures:
    """Vectors of the page images and the place of each vector."""

    def __init__(self, index: TokenIndex, sizes: list[tuple[float, float]], edge: int):
        self.index, self.sizes, self.edge = index, sizes, edge

    def page(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Vectors of the small tiles with their places; the overview tile is too coarse for boxes."""
        vectors, spans = self.index.page(i)
        # the same size in pixels as the picture that was read, otherwise the tiles could differ;
        # rounded first, because 612.00003 points are 1700 pixels and not 1701
        pixels = (math.ceil(round(side * LABEL_DPI / 72, 3)) for side in self.sizes[i])
        area = places(plan(*pixels, self.edge))
        rows = np.flatnonzero(spans[:, 1] > spans[:, 0])
        if len(rows) != len(area):
            raise ValueError(f"page {i}: {len(rows)} image vectors, but {len(area)} places")
        number = spans[rows, 0]
        fine = number < len(area) - 64 if len(area) > 64 else number >= 0
        return vectors[rows[fine]], area[number[fine]]


class Finder:
    """Marks the evidence on a page with a trained scorer."""

    def __init__(self, index: UnitIndex, tokens: TokenIndex, scorer: BoxScorer | None = None,
                 pictures: PagePictures | None = None):
        self.index, self.tokens, self.scorer, self.pictures = index, tokens, scorer, pictures

    def signals(self, asked: Asked, page: int, statistics: BM25 | None = None) -> dict[str, np.ndarray]:
        """All numbers for the units of one page."""
        extra = None
        if self.pictures is not None and asked.image is not None:
            layout = self.index.layouts[page]
            extra = image_signals(asked.image, *self.pictures.page(page), layout.width, layout.height,
                                  self.index.units[page])
        return page_signals(self.index, page, asked.english, asked.words, self.tokens, extra, statistics)

    def look(self, asked: Asked, page: int, scorer: BoxScorer | None = None,
             statistics: BM25 | None = None) -> Found:
        """Chooses the evidence on a page, whether or not the page is a good one."""
        items = self.index.units[page]
        if not items:                                              # a page without text and figures
            return Found(page, np.zeros(0), np.zeros(0, int), [], dict.fromkeys(SUMMARY, 0.0))
        scorer = scorer or self.scorer
        signals = self.signals(asked, page, statistics)
        shares = scorer.shares(matrix(signals, scorer.names))
        size = np.array([(u.box[2] - u.box[0]) * (u.box[3] - u.box[1]) for u in items])
        chosen, layout = choose(shares, size, scorer.scale), self.index.layouts[page]
        return Found(page, shares, chosen, merge(items, chosen, (0.0, 0.0, layout.width, layout.height)),
                     self.summary(asked, page, signals, shares, size, chosen, statistics))

    def text(self, page: int, mark: Mark) -> str:
        """Text of a marked place for the answer model. Rows of a table get its caption and its first row."""
        items, blocks = self.index.units[page], self.index.layouts[page].blocks
        lines, seen = [], set()
        for i in mark.units:
            unit = items[i]
            if unit.kind == "row" and unit.block not in seen:
                seen.add(unit.block)
                table = [k for k, u in enumerate(items) if u.block == unit.block]
                group = self.index.groups[page]
                lines += [b.text for k, b in enumerate(blocks) if group[k] == unit.block and k != unit.block
                          and CAPTION.match(b.text) and not any(items[j].block == k for j in mark.units)]
                if table[0] not in mark.units:
                    lines.append(items[table[0]].text)
            lines.append(unit.text)
        return "\n".join(line for line in lines if line.strip())

    def summary(self, asked: Asked, page: int, signals: dict[str, np.ndarray], shares: np.ndarray,
                size: np.ndarray, chosen: np.ndarray, statistics: BM25 | None) -> dict[str, float]:
        """The page in a few numbers for the decision whether it shows the evidence at all."""
        stems = set(words(asked.english))
        weight = {w: (statistics or self.index.pages).weight(w) for w in stems}
        part = slice(self.index.starts[page], self.index.starts[page + 1])
        there = frozenset().union(*self.index.vocabulary[part])
        expected = 2 * (shares * size)[chosen].sum() / (size[chosen].sum() + (shares * size).sum() + 1e-9)
        return {"unit_cover": float(signals["cover"].max()), "unit_late": float(signals["late"].max()),
                "unit_share": float(signals["late_share"].max()), "marked": float(shares.max()),
                "expected": float(expected),
                "page_cover": sum(weight[w] for w in stems & there) / (sum(weight.values()) or 1.0)}


SUMMARY = ("unit_cover", "unit_late", "unit_share", "marked", "expected", "page_cover")
