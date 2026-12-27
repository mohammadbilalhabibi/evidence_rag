"""Numbers for the evaluation: ranking, marked areas, "not found" decisions and their uncertainty."""

from collections.abc import Callable, Sequence

import numpy as np

from .data import Box
from .settings import SEED

# --- finding pages ---------------------------------------------------------------------------------

def ndcg(ranking: Sequence[int], relevance: dict[int, int], k: int = 10) -> float:
    """NDCG@k as in trec_eval and MTEB: the gain is the label itself (1 or 2), not 2**label - 1."""
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    gains = [relevance.get(p, 0) for p in ranking[:k]]
    best = sorted(relevance.values(), reverse=True)[:k]
    ideal = float(np.dot(best, discount[:len(best)]))
    return float(np.dot(gains, discount[:len(gains)])) / ideal if ideal else 0.0


def recall(ranking: Sequence[int], relevant: Sequence[int], k: int) -> float:
    """Share of the relevant pages among the first k results."""
    wanted = set(relevant)
    return len(wanted.intersection(ranking[:k])) / len(wanted) if wanted else 0.0


def hit(ranking: Sequence[int], relevant: Sequence[int], k: int) -> float:
    """1 if at least one relevant page is among the first k results."""
    return float(bool(set(relevant).intersection(ranking[:k])))


# --- marking the evidence --------------------------------------------------------------------------

def areas(a: Sequence[Box], b: Sequence[Box]) -> tuple[float, float, float]:
    """Exact area of zone a, of zone b and of their overlap. A zone is the union of its boxes.

    All box edges together cut the page into a small grid. Every cell lies completely inside or
    outside of each box, so no rounding to pixels is needed.
    """
    boxes = [*a, *b]
    if not boxes:
        return 0.0, 0.0, 0.0
    xs = np.unique([x for box in boxes for x in (box[0], box[2])])
    ys = np.unique([y for box in boxes for y in (box[1], box[3])])
    cell = np.outer(np.diff(ys), np.diff(xs))
    masks = []
    for zone in (a, b):
        mask = np.zeros(cell.shape, bool)
        for x0, y0, x1, y1 in zone:
            mask[np.searchsorted(ys, y0):np.searchsorted(ys, y1),
                 np.searchsorted(xs, x0):np.searchsorted(xs, x1)] = True
        masks.append(mask)
    return (float(cell[masks[0]].sum()), float(cell[masks[1]].sum()),
            float(cell[masks[0] & masks[1]].sum()))


def overlaps(boxes: Sequence[Box], zone: Sequence[Box]) -> np.ndarray:
    """Area that each single box shares with a zone (the same rule as in `areas`, for many boxes)."""
    if not boxes or not zone:
        return np.zeros(len(boxes))
    xs = np.unique([x for box in zone for x in (box[0], box[2])])
    ys = np.unique([y for box in zone for y in (box[1], box[3])])
    inside = np.zeros((len(ys) - 1, len(xs) - 1), bool)            # cells of the grid that belong to the zone
    for x0, y0, x1, y1 in zone:
        inside[np.searchsorted(ys, y0):np.searchsorted(ys, y1),
               np.searchsorted(xs, x0):np.searchsorted(xs, x1)] = True
    x0, y0, x1, y1 = np.asarray(boxes, float).T[..., None]
    wide = np.clip(np.minimum(x1, xs[1:]) - np.maximum(x0, xs[:-1]), 0, None)
    high = np.clip(np.minimum(y1, ys[1:]) - np.maximum(y0, ys[:-1]), 0, None)
    return np.einsum("by,yx,bx->b", high, inside, wide)


def zone_f1(predicted: Sequence[Box], human: Sequence[Box]) -> float:
    """F1 (Dice) of two zones, computed over the area."""
    size_a, size_b, both = areas(predicted, human)
    return 2 * both / (size_a + size_b) if size_a + size_b else 0.0


def zone_iou(predicted: Sequence[Box], human: Sequence[Box]) -> float:
    """Intersection over union of two zones."""
    size_a, size_b, both = areas(predicted, human)
    return both / (size_a + size_b - both) if size_a + size_b else 0.0


def best_annotator(score: Callable, predicted: Sequence[Box], zones: dict[int, list[Box]]) -> float:
    """Highest score over the annotators of a page, the rule of the ViDoRe v3 paper."""
    return max(score(predicted, zone) for zone in zones.values())


# --- saying "not found" ----------------------------------------------------------------------------

def auroc(positive: Sequence[float], negative: Sequence[float]) -> float:
    """Probability that a random positive example scores higher than a random negative one."""
    from scipy.stats import rankdata
    ranks = rankdata(np.concatenate([positive, negative]))
    n, m = len(positive), len(negative)
    return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * m))


# --- uncertainty -----------------------------------------------------------------------------------

def per_question(values: Sequence[float], questions: Sequence[int]) -> np.ndarray:
    """Mean over the pages of every question. Otherwise the few questions with very many pages would
    decide the result: on HR 10 % of the questions have 35 % of the labelled pages.
    """
    _, index = np.unique(np.asarray(questions), return_inverse=True)
    return np.bincount(index, np.asarray(values, float)) / np.bincount(index)


def interval(values: Sequence[float], questions: Sequence[int] | None = None, rounds: int = 2000,
             seed: int = SEED) -> tuple[float, float, float]:
    """Mean over questions with a 95 % bootstrap interval (questions are drawn, not pages)."""
    means = np.asarray(values, float) if questions is None else per_question(values, questions)
    draw = np.random.default_rng(seed).integers(0, len(means), (rounds, len(means)))
    return float(means.mean()), *(float(v) for v in np.percentile(means[draw].mean(1), [2.5, 97.5]))


def interval_of(statistic: Callable[[np.ndarray], float], n: int, rounds: int = 2000,
                seed: int = SEED) -> tuple[float, float, float]:
    """Any statistic of n questions with a 95 % interval; `statistic` gets the drawn row numbers."""
    rng = np.random.default_rng(seed)
    values = [statistic(rng.integers(0, n, n)) for _ in range(rounds)]
    return (float(statistic(np.arange(n))),
            *(float(v) for v in np.nanpercentile(values, [2.5, 97.5])))
