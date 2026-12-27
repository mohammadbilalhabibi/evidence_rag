"""Decides which units of a page go into the evidence box, and draws the boxes.

A small model predicts for every unit which share of it people would mark. From these shares follows
the choice with the best expected F1; no threshold has to be guessed.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import Box
from .pdftext import join, overlap
from .signals import Unit


def choose(share: np.ndarray, size: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Units with the highest expected F1. `share` is the expected marked share of each unit.

    If the units S are chosen, the expected F1 of the marked area is about
    2 * sum_S(share * size) / (sum_S(size) + sum_all(share * size)). For a fixed total the best S
    always consists of the units with the largest shares, so only the cut has to be found.
    `scale` corrects the total if the model expects too much or too little evidence.
    """
    order = np.argsort(-share, kind="stable")
    gain = np.cumsum(share[order] * size[order])
    f1 = 2 * gain / (np.cumsum(size[order]) + scale * gain[-1] + 1e-12)
    return np.sort(order[:int(f1.argmax()) + 1])


@dataclass
class Mark:
    """One evidence box and the units inside."""

    box: Box
    units: list[int]


MARGIN = 6.0                                   # points; people leave some space around the text


def widen(box: Box, page: Box, margin: float = MARGIN) -> Box:
    """A little space on all sides, but never outside of the page."""
    return (max(page[0], box[0] - margin), max(page[1], box[1] - margin),
            min(page[2], box[2] + margin), min(page[3], box[3] + margin))


def merge(items: Sequence[Unit], chosen: Sequence[int], page: Box, reach: float = 2.0,
          margin: float = MARGIN) -> list[Mark]:
    """Joins chosen units that stand directly below each other, like a person who draws one box."""
    marks: list[Mark] = []
    for i in map(int, chosen):
        unit = items[i]
        for mark in marks:
            box = mark.box
            gap = max(unit.box[1] - box[3], box[1] - unit.box[3])
            if overlap(box[0], box[2], unit.box[0], unit.box[2]) > 0.5 and gap < reach * max(8.0, unit.size):
                mark.box = join(box, unit.box)
                mark.units.append(i)
                break
        else:
            marks.append(Mark(unit.box, [i]))
    for mark in marks:
        mark.box = widen(mark.box, page, margin)
    return marks


def matrix(signals: dict[str, np.ndarray], names: Sequence[str]) -> np.ndarray:
    """Signals of one page as a table: units x names."""
    return np.stack([np.asarray(signals[name], np.float32) for name in names], axis=1)


SETTINGS = {"objective": "cross_entropy", "learning_rate": 0.04, "num_leaves": 12, "min_data_in_leaf": 60,
            "feature_fraction": 0.6, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0,
            "verbose": -1, "seed": 0, "deterministic": True, "force_row_wise": True, "num_threads": 2}


class BoxScorer:
    """Gradient boosted trees that predict the marked share of a unit."""

    def __init__(self, booster, names: Sequence[str], scale: float = 1.0, made_from: str = ""):
        self.booster, self.names, self.scale = booster, list(names), scale
        self.made_from = made_from             # checksum of the code that made the signals of the training

    @classmethod
    def fit(cls, table: np.ndarray, target: np.ndarray, weight: np.ndarray, names: Sequence[str],
            rounds: int = 250, **settings) -> "BoxScorer":
        import lightgbm as lgb
        data = lgb.Dataset(table, target, weight=weight, feature_name=list(names), free_raw_data=True)
        return cls(lgb.train(SETTINGS | settings, data, rounds), names)

    def shares(self, table: np.ndarray) -> np.ndarray:
        return self.booster.predict(table, num_threads=1)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"names": self.names, "scale": self.scale, "made_from": self.made_from,
                                    "trees": self.booster.model_to_string()}), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BoxScorer":
        import lightgbm as lgb
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(lgb.Booster(model_str=data["trees"]), data["names"], data["scale"],
                   data["made_from"])
