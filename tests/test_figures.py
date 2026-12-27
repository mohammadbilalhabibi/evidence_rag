"""The closer look at the results: fair comparison of two groups of questions."""

import numpy as np
import pytest

pytest.importorskip("matplotlib")
from experiments.figures import gain, gap, how_definite, proven_replies, sequences, three_ways  # noqa: E402


def test_gap_uses_the_mix_of_the_second_group():
    people = np.array([True] * 4 + [False] * 4)
    good = np.array([1, 1, 1, 0, 1, 0, 0, 0], bool)
    cell = np.array([0, 0, 0, 1, 0, 1, 1, 1])  # people: easy cell 3 of 3, hard cell 0 of 1
    assert gap(good, people, np.zeros(8, int)) == pytest.approx(0.5)      # 75 % against 25 %
    assert gap(good, people, cell) == pytest.approx(0.0)           # inside the cells there is no difference
    people, cell = np.array([1, 1, 0, 1, 0, 0, 0], bool), np.array([0, 0, 0, 1, 1, 1, 1])
    good = np.array([1, 1, 0, 0, 0, 0, 0], bool)                   # a difference only in the small first cell
    assert gap(good, people, cell) == pytest.approx(0.25)          # the mix of people would give 0.67


def test_gap_leaves_out_cells_with_only_one_group():
    people, good = np.array([True, False, False]), np.array([True, False, True])
    assert gap(good, people, np.array([0, 0, 1])) == pytest.approx(1.0)
    assert np.isnan(gap(good, people, np.array([0, 1, 1])))


def test_every_question_has_two_marks():
    for name, count in {"industrial": 283, "hr": 318}.items():
        kinds = how_definite(name)
        assert len(kinds) == count and set(kinds) == {"definite", "between", "broad"}


def test_wrong_answers_without_the_visible_relative():
    wrong = np.array([1, 1, 0, 0, 1, 0, 0, 0], bool)               # four questions in two languages
    less = np.array([0, 1, 0, 0, 0, 0, 0, 0], bool)                # without the pages of the relative
    left = np.array([1, 0, 0, 0], bool)                            # it stayed visible for the first question
    number = np.array([0, 1, 2, 3] * 2)
    shares = {k: v[0] for k, v in three_ways(wrong, less, left[number], number).items()}
    assert shares == {"as measured": pytest.approx(3 / 8), "without these questions": pytest.approx(1 / 6),
                      "without its pages": pytest.approx(1 / 8)}


def test_gain_of_a_confidence_that_separates_perfectly():
    good, bad = np.linspace(0.6, 0.9, 50), np.linspace(0.1, 0.4, 50)
    assert gain(good, bad, good, good) == (pytest.approx(0.5),) * 3      # 1.0 against guessing
    assert gain(good, bad, good, bad) == (pytest.approx(0.0),) * 3


def test_proven_replies_are_counted_per_reply():
    found = proven_replies("industrial", "en")
    assert set(found) == {"complete", "topic missing", "proof missing"}
    assert all(0 <= proven <= replies <= 100 for proven, replies in found.values())


def test_sequences_ignore_punctuation():
    assert sequences("Turn off, the main (red) switch now!", 6) == {
        ("turn", "off", "the", "main", "red", "switch"), ("off", "the", "main", "red", "switch", "now")}
