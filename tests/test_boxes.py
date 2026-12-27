"""Choosing units and joining them to boxes."""

from itertools import combinations

import numpy as np

from evidence_rag.boxes import BoxScorer, choose, merge
from evidence_rag.signals import Unit


def expected_f1(share, size, picked):
    return 2 * (share * size)[picked].sum() / (size[picked].sum() + (share * size).sum())


def test_choice_is_the_best_of_all_possible_sets():
    rng = np.random.default_rng(0)
    for _ in range(50):
        share, size = rng.random(7), rng.uniform(0.2, 3, 7)
        every = [list(c) for n in range(1, 8) for c in combinations(range(7), n)]
        best = max(expected_f1(share, size, c) for c in every)
        assert np.isclose(expected_f1(share, size, choose(share, size)), best)


def test_one_sure_unit_is_enough_but_equal_units_are_taken_together():
    size = np.ones(5)
    assert choose(np.array([0.05, 0.9, 0.05, 0.1, 0.0]), size).tolist() == [1]
    assert choose(np.full(5, 0.3), size).tolist() == [0, 1, 2, 3, 4]


def unit(x0, y0, x1, y1):
    return Unit("text", (x0, y0, x1, y1), "text", 0, (0, 4), 10.0, 1)


def test_neighbours_become_one_box_but_columns_stay_apart():
    items = [unit(50, 100, 280, 150), unit(50, 158, 280, 200), unit(320, 100, 550, 150),
             unit(50, 400, 280, 450)]
    marks = merge(items, [0, 1, 2, 3], (0, 0, 600, 800), margin=0)
    assert [p.box for p in marks] == [(50, 100, 280, 200), (320, 100, 550, 150), (50, 400, 280, 450)]
    assert [p.units for p in marks] == [[0, 1], [2], [3]]


def test_scorer_learns_and_survives_saving(tmp_path):
    rng = np.random.default_rng(0)
    table = rng.random((1500, 3)).astype(np.float32)
    target = (table[:, 1] > 0.7).astype(float)
    model = BoxScorer.fit(table, target, np.ones(1500), ["a", "b", "c"], rounds=60)
    share = model.shares(table)
    assert share[target == 1].min() > share[target == 0].max()
    model.scale = 0.8
    model.save(tmp_path / "scorer.json")
    again = BoxScorer.load(tmp_path / "scorer.json")
    assert np.allclose(again.shares(table), share) and again.scale == 0.8 and again.names == ["a", "b", "c"]


def test_boxes_have_some_space_but_stay_on_the_page():
    mark, = merge([unit(2, 100, 280, 150)], [0], (0, 0, 600, 152))
    assert mark.box == (0, 94, 286, 152)
