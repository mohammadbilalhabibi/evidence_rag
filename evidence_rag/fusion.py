"""Joins the rankings of several search methods.

The scores of BM25, of text vectors and of image vectors have different scales, so only the ranks are
used (reciprocal rank fusion, Cormack et al. 2009): a page gets 1 / (60 + rank) from every method.
"""

from collections.abc import Sequence

import numpy as np

DEPTH = 60


def ranks(table: np.ndarray) -> np.ndarray:
    """Rank of every page for every question, the best page has rank 1. Hidden pages have -inf."""
    order = np.argsort(-table, axis=1, kind="stable")
    out = np.empty_like(order)
    np.put_along_axis(out, order, np.arange(1, table.shape[1] + 1)[None], axis=1)
    return out


def fuse(tables: Sequence[np.ndarray], weights: Sequence[float] | None = None) -> np.ndarray:
    """One table (questions x pages) from several. Pages that a method hides stay hidden."""
    weights = [1.0] * len(tables) if weights is None else weights
    out = sum(w / (DEPTH + ranks(t)) for t, w in zip(tables, weights))
    hidden = np.any([np.isneginf(t) for t in tables], axis=0)
    return np.where(hidden, -np.inf, out).astype(np.float32)
