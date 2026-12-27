"""The decision between an answer and "not found"."""

import numpy as np

from evidence_rag.refuse import Judge, best_limit, candidates, list_signals, rates


def one_document(pages):
    """Document and page number of every page, and the mask of the pages with text (all of them)."""
    return np.stack([np.zeros(pages, int), np.arange(pages)], axis=1), np.ones(pages, bool)


def test_hidden_pages_are_never_judged():
    fused = np.array([0.3, -np.inf, 0.9, -np.inf])
    assert candidates(fused, 10).tolist() == [2, 0]


def test_a_clear_winner_looks_different_from_a_tie():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, 200)
    clear, tie = noise.copy(), noise.copy()
    clear[7] = noise.max() + 5
    tie[7] = noise.max() + 0.01
    a = list_signals({"words": clear}, clear, np.array([7]), *one_document(200))
    b = list_signals({"words": tie}, tie, np.array([7]), *one_document(200))
    assert a["words_z"][0] > b["words_z"][0] + 4 and a["words_lead"][0] > b["words_lead"][0] + 4
    assert a["words_first"][0] == b["words_first"][0] == 1


def test_signals_do_not_see_hidden_pages():
    row = np.array([1.0, 2.0, 3.0, 9.0])
    shown = np.where([False, False, False, True], -np.inf, row)
    signals = list_signals({"words": shown}, shown, np.array([2]), *one_document(4))
    assert signals["words_first"][0] == 1 and signals["words_lead"][0] == 1
    assert np.isfinite(signals["words_z"][0])


def test_neighbouring_pages_support_each_other():
    # the data set sorts pages as text: 0, 1, 10, 11, 2 ...; the place in the list says nothing
    where = np.array([(0, 0), (0, 1), (0, 10), (0, 11), (0, 2), (1, 3)])
    row = np.arange(6.0)
    signals = list_signals({"words": row}, row, np.array([1, 2, 4, 5]), where, np.ones(6, bool))
    assert signals["near"].tolist() == [1, 0, 1, 0]        # 1 and 2 are neighbours; 3 is another document
    assert np.allclose(signals["together"], [3 / 4, 3 / 4, 3 / 4, 1 / 4])


def test_pages_without_text_change_nothing():
    rng = np.random.default_rng(2)
    row = rng.normal(0.8, 0.02, 50)
    chosen = np.array([int(row.argmax()), 3])
    before = list_signals({"e5": row}, row, chosen, *one_document(50))
    where, with_text = one_document(70)
    with_text[50:] = False
    more = np.concatenate([row, np.full(20, -1.0)])        # 20 empty pages with the lowest score
    after = list_signals({"e5": more}, more, chosen, where, with_text)
    assert all(np.allclose(before[k], after[k]) for k in before)


def test_judge_learns_and_survives_saving(tmp_path):
    rng = np.random.default_rng(1)
    good, bad = rng.normal(1, 1, (300, 2)), rng.normal(-1, 1, (300, 2))
    judge = Judge.fit(np.concatenate([good, bad]), np.repeat([1, 0], 300), ["a", "b"])
    judge.limit = 0.4
    signals = {"a": np.array([2.0, -2.0, 1e9]), "b": np.array([2.0, -2.0, 0.0])}
    chance = judge.chance(signals)
    assert chance[0] > 0.9 and chance[1] < 0.1 and chance[2] < 1
    judge.save(tmp_path / "judge.json")
    again = Judge.load(tmp_path / "judge.json")
    assert np.allclose(again.chance(signals), chance) and again.limit == 0.4


def test_the_limit_separates_and_both_errors_are_counted():
    answerable, hidden = np.array([0.9, 0.8, 0.7, 0.2]), np.array([0.1, 0.3, 0.4, 0.75])
    limit = best_limit(answerable, hidden)
    assert 0.4 < limit < 0.7
    assert rates(answerable, hidden, limit) == (0.25, 0.25)
