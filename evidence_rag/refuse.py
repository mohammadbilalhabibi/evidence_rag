"""Is the proof there at all? Decides between an answer and "not found in these documents".

The best pages of the search are judged one by one: a small model (logistic regression) turns the
signals of a page into the chance that people would have marked it. The highest chance is the
confidence of the system. Below a limit that was fixed in advance it says "not found".
"""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

CANDIDATES = 10                                # pages of the joined ranking that are judged


def candidates(fused: np.ndarray, number: int = CANDIDATES) -> np.ndarray:
    """The best visible pages of a joined ranking, best first."""
    order = np.argsort(-fused, kind="stable")[:number]
    return order[~np.isneginf(fused[order])]


def list_signals(rows: dict[str, np.ndarray], fused: np.ndarray, chosen: np.ndarray,
                 where: np.ndarray, with_text: np.ndarray) -> dict[str, np.ndarray]:
    """What the result lists say about each chosen page. `rows` has one row of scores per method.

    score: the score itself; z: how far it stands out from all pages; lead: distance to the best
    other page; first: 1 / rank. `near`: a page next to it is among the chosen pages, too.
    `together`: share of the chosen pages that come from the same document as this page.

    `where` holds the document and the page number of every page. Only pages in `with_text` count for
    the mean and the spread: a page without words gets a very low score from every method, and the
    number of such pages would otherwise decide how far all other pages stand out.
    """
    out = {}
    for name, row in rows.items():
        visible = ~np.isneginf(row)
        seen = row[visible]
        usual = row[visible & with_text] if (visible & with_text).any() else seen
        ordered = np.sort(seen)[::-1]
        best, second = ordered[0], ordered[min(1, len(ordered) - 1)]
        value = row[chosen]
        out[f"{name}_score"] = value
        out[f"{name}_z"] = (value - usual.mean()) / (usual.std() + 1e-9)
        out[f"{name}_lead"] = value - np.where(value == best, second, best)
        out[f"{name}_first"] = 1.0 / (1 + (seen[None] > value[:, None]).sum(axis=1))
    out["fused"] = fused[chosen] / max(1, len(rows))
    document, number = where[chosen].T
    same = document[:, None] == document[None]
    out["near"] = (same & (np.abs(number[:, None] - number[None]) == 1)).any(axis=1)
    out["together"] = same.mean(axis=1)
    return {name: np.asarray(v, float) for name, v in out.items()}


class Judge:
    """Logistic regression with its scaling: chance that a page contains the evidence."""

    def __init__(self, names: Sequence[str], mean: np.ndarray, spread: np.ndarray, weights: np.ndarray,
                 bias: float, limit: float = 0.5, made_from: str = ""):
        self.names, self.mean, self.spread = list(names), np.asarray(mean), np.asarray(spread)
        self.weights, self.bias, self.limit = np.asarray(weights), float(bias), float(limit)
        self.made_from = made_from             # checksum of the code that made the signals of the training

    @classmethod
    def fit(cls, table: np.ndarray, target: np.ndarray, names: Sequence[str],
            weight: np.ndarray | None = None, strength: float = 0.1) -> "Judge":
        """`strength` is the inverse of the penalty for large weights (small = simple model)."""
        from sklearn.linear_model import LogisticRegression
        mean, spread = table.mean(axis=0), table.std(axis=0) + 1e-9
        model = LogisticRegression(C=strength, max_iter=2000)
        model.fit((table - mean) / spread, target, sample_weight=weight)
        return cls(names, mean, spread, model.coef_[0], model.intercept_[0])

    def chance(self, signals: dict[str, np.ndarray]) -> np.ndarray:
        """Chance for every page; values far outside of what the training saw are cut to 4 spreads."""
        table = np.stack([np.asarray(signals[n], float) for n in self.names], axis=1)
        scaled = np.clip((table - self.mean) / self.spread, -4, 4)
        return 1 / (1 + np.exp(-(scaled @ self.weights + self.bias)))

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({
            "names": self.names, "mean": self.mean.tolist(), "spread": self.spread.tolist(),
            "weights": self.weights.tolist(), "bias": self.bias, "limit": self.limit,
            "made_from": self.made_from}, indent=1),
            encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Judge":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def rates(answerable: np.ndarray, hidden: np.ndarray, limit: float) -> tuple[float, float]:
    """Wrong refusals and wrong answers if the system answers from this confidence on."""
    return float(np.mean(answerable < limit)), float(np.mean(hidden >= limit))


def best_limit(answerable: np.ndarray, hidden: np.ndarray) -> float:
    """The limit with the smallest sum of both error rates (between two observed values)."""
    values = np.unique(np.concatenate([answerable, hidden]))
    middle = np.concatenate([[values[0] - 1e-6], (values[1:] + values[:-1]) / 2, [values[-1] + 1e-6]])
    return float(min(middle, key=lambda limit: sum(rates(answerable, hidden, limit))))
