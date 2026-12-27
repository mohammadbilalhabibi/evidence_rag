"""Joining rankings."""

import numpy as np

from evidence_rag.fusion import DEPTH, fuse, ranks


def test_ranks_start_at_one_and_keep_the_order_of_equal_pages():
    assert ranks(np.array([[0.2, 0.9, 0.2, 0.5]])).tolist() == [[3, 1, 4, 2]]


def test_a_page_that_both_methods_like_wins():
    words, meaning = np.array([[9.0, 8.0, 1.0, 2.0, 3.0]]), np.array([[0.1, 0.8, 0.9, 0.3, 0.2]])
    joined = fuse([words, meaning])[0]
    assert joined.argmax() == 1
    assert np.isclose(joined[1], 2 / (DEPTH + 2))


def test_the_scale_of_the_scores_does_not_matter():
    a, b = np.random.default_rng(0).random((2, 3, 20))
    assert np.allclose(fuse([a, b]), fuse([1000 * a - 5, b]))


def test_hidden_pages_stay_hidden():
    words = np.array([[5.0, -np.inf, 1.0]])
    assert np.isneginf(fuse([words, np.array([[0.1, 0.9, 0.2]])])[0, 1])
