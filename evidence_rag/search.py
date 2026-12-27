"""Searches a set of documents with several methods and looks closely at the best pages."""

from collections.abc import Sequence

import numpy as np

from .bm25 import BM25, words
from .boxes import BoxScorer
from .build import open_images, passage_index, text_index
from .data import Page, load_pages
from .dense import best_per_page
from .evidence import Asked, Finder, Found, PagePictures
from .fusion import fuse
from .pages import layouts, page_text
from .refuse import candidates, list_signals
from .signals import UnitIndex


def examine(asked: Asked, raw: dict[str, np.ndarray], seen: BM25, find: Finder, where: np.ndarray,
            scorer: BoxScorer | None = None) -> tuple[np.ndarray, dict[str, np.ndarray], list[Found]]:
    """The best pages of all methods together, their signals for the judge and the evidence on them.

    `raw` holds one row of scores per method, hidden pages have minus infinity. `seen` knows the word
    statistics of the visible pages, `where` comes from `positions`. Nothing is returned if every page
    is hidden.
    """
    fused = fuse([r[None] for r in raw.values()])[0]
    chosen = candidates(fused)
    if not len(chosen):
        return chosen, {}, []
    stems = words(asked.english)
    length = {"bm25": sum(seen.weight(w) for w in set(stems)) or 1.0, "colbert": len(asked.words)}
    if asked.image is not None:
        length["vision"] = len(asked.image)
    signals = list_signals({s: r / length.get(s, 1.0) for s, r in raw.items()}, fused, chosen, where,
                           find.index.with_text)
    signals["bm25_per_word"] = raw["bm25"][chosen] / max(1, len(stems))
    signals["known"] = np.full(len(chosen), seen.known(asked.english))
    found = [find.look(asked, int(page), scorer, seen) for page in chosen]
    signals |= {key: np.array([f.summary[key] for f in found]) for key in found[0].summary}
    return chosen, signals, found


def positions(pages: Sequence[Page]) -> np.ndarray:
    """Number of the document and number of the page in it, for every page."""
    return np.stack([np.unique([p.doc for p in pages], return_inverse=True)[1], [p.number for p in pages]],
                    axis=1)


class Library:
    """A prepared set of documents (see build.py)."""

    def __init__(self, name: str, scorer: BoxScorer, edge: int | None = None):
        self.name, self.pages = name, load_pages(name)
        self.layouts = layouts(name, self.pages)
        self.words = BM25([page_text(p)[0] for p in self.layouts])
        self.passages, self.page_of = passage_index(name, self.pages)
        pictures = PagePictures(open_images(name, self.pages, edge),
                                [(p.width, p.height) for p in self.layouts], edge) if edge else None
        self.where = positions(self.pages)
        self.find = Finder(UnitIndex(self.layouts), text_index(name, self.pages), scorer, pictures)

    def scores(self, asked: Asked, sentence: np.ndarray,
               hidden: np.ndarray | None = None) -> tuple[dict[str, np.ndarray], BM25]:
        """One row of scores per method and the word statistics of the visible pages.

        `sentence` is the e5 vector of the English question. `hidden` marks pages that must not be
        found (only for tests with questions without an answer).
        """
        seen = self.words if hidden is None else self.words.without(hidden)
        out = {"bm25": seen.scores(asked.english),
               "colbert": self.find.tokens.scores([asked.words])[0],
               "e5": best_per_page((self.passages @ sentence)[None], self.page_of, len(self.pages))[0]}
        if self.find.pictures is not None and asked.image is not None:
            out["vision"] = self.find.pictures.index.scores([asked.image])[0]
        if hidden is not None:
            out = {name: np.where(hidden, -np.inf, row) for name, row in out.items()}
        return out, seen


def document_titles(names: Sequence[str]) -> dict[str, str]:
    """Readable names: 'joint_employment_report_2025-KE0125018ENN' -> 'Joint employment report 2025'."""
    out = {}
    for name in names:
        title = name.rpartition("-")[0] if name[-3:] == "ENN" else name
        title = " ".join("EU" if word == "eu" else word for word in title.split("_"))
        out[name] = title[:1].upper() + title[1:]
    return out
