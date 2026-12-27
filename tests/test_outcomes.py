"""The end of every question: right place, wrong place or not found."""

import numpy as np

from experiments import outcomes
from experiments.outcomes import RIGHT, Trials, ends, judge_all, limit_for, separation, stretched


def trials():
    """Two questions with two candidate pages each, in all three situations."""
    question = np.tile([0, 0, 1, 1], 3)
    situation = np.repeat([0, 1, 2], 4)
    labelled = np.array([True, False, True, False] + [False] * 8)
    f1 = np.array([0.8, 0.0, RIGHT - 0.01, 0.0] + [0.0] * 8)
    chance = np.array([0.9, 0.2, 0.3, 0.6, 0.1, 0.05, 0.2, 0.1, 0.7, 0.1, 0.2, 0.1])
    return Trials({"question": question, "situation": situation, "place": np.tile([0, 1], 6),
                   "page": np.arange(12), "labelled": labelled, "f1": f1, "signal": chance})


def test_the_judge_never_learns_from_a_question_that_touches_the_part(monkeypatch):
    learned = []

    class Judge:
        def chance(self, signals):
            return np.full(len(signals["signal"]), 0.5)

    def fit(all_trials, rows, names):
        learned.append({int(q) for t, r in zip(all_trials, rows) for q in t.question[r]})
        return Judge()
    monkeypatch.setattr(outcomes, "fit_judge", fit)
    values = judge_all([trials()], [({0}, {0, 1}), ({1}, {1})], ["signal"])
    assert learned == [set(), {0}] and values[0].tolist() == [0.5] * 12


def test_the_page_with_the_highest_chance_counts():
    t = trials()
    top, row = t.best(t.columns["signal"])
    assert top.tolist() == [[0.9, 0.6], [0.1, 0.2], [0.7, 0.2]]
    assert row[0].tolist() == [0, 3]


def test_a_labelled_page_with_a_poor_box_is_not_the_right_place():
    t = trials()
    assert t.right.tolist() == [True] + [False] * 11
    assert t.names == ["signal"]


def test_every_question_has_exactly_one_end():
    t = trials()
    top, row = t.best(t.columns["signal"])
    out = ends(top, t.right[row[0]], limit=0.5)
    for situation in out.values():
        assert abs(sum(situation[k][0] for k in ("right place", "wrong place", "not found")) - 1) < 1e-9
    assert out["complete"]["right place"][0] == 0.5 and out["complete"]["wrong place"][0] == 0.5
    assert out["complete"]["right among the answers"][0] == 0.5
    assert out["proof missing"]["wrong place"][0] == 0.5 and out["topic missing"]["not found"][0] == 1


def test_a_question_without_visible_pages_is_not_found():
    t = trials()
    keep = ~((t.question == 1) & (t.situation == 1))
    t = Trials({name: column[keep] for name, column in t.columns.items()})
    top, row = t.best(t.columns["signal"])
    assert top[1, 1] == -np.inf and np.isfinite(np.delete(top.ravel(), 3)).all()
    assert ends(top, t.right[row[0]], limit=0.05)["topic missing"]["not found"][0] == 0.5


def test_the_limit_keeps_its_promise():
    rng = np.random.default_rng(0)
    top = np.stack([rng.uniform(0.3, 1, 200), rng.uniform(0, 0.7, 200), rng.uniform(0.1, 0.9, 200)])
    limit = limit_for(top, allowed=0.2)
    assert np.mean(top[1] >= limit) == 0.2
    found = separation(top)
    assert found["topic missing"][0] > found["proof missing"][0] > 0.5


def test_stretching_keeps_the_order():
    chance = np.array([0.30, 0.31, 0.35])
    wide = stretched(chance, 8.0, 5.0)
    assert np.all(np.diff(wide) > 0) and wide[2] - wide[0] > 0.2 and 0 < wide[0] < wide[2] < 1
