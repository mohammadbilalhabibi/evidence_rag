"""The metrics against values that can be worked out with pen and paper."""

import numpy as np
import pytest

from evidence_rag.metrics import (
    areas,
    auroc,
    best_annotator,
    interval,
    ndcg,
    overlaps,
    per_question,
    recall,
    zone_f1,
    zone_iou,
)


def test_ndcg_uses_the_label_as_gain():
    relevance = {1: 2, 2: 1}
    assert ndcg([1, 2, 3], relevance) == pytest.approx(1.0)
    # page 2 first: (1/log2(2) + 2/log2(3)) / (2/log2(2) + 1/log2(3)); 2**label - 1 would give 0.797
    assert ndcg([2, 1, 3], relevance) == pytest.approx((1 + 2 / np.log2(3)) / (2 + 1 / np.log2(3)))
    assert ndcg([7, 8, 9], relevance) == 0.0


def test_ndcg_with_more_relevant_pages_than_places():
    assert ndcg(list(range(10)), {i: 1 for i in range(30)}) == pytest.approx(1.0)


def test_recall_counts_each_page_once():
    assert recall([5, 5, 1], [5, 9], 3) == 0.5


def test_overlapping_boxes_are_not_counted_twice():
    zone = [(0, 0, 10, 10), (5, 0, 15, 10)]
    assert areas(zone, zone) == (150, 150, 150)
    assert zone_f1(zone, [(0, 0, 15, 10)]) == pytest.approx(1.0)


def test_f1_and_iou_of_half_a_box():
    assert zone_f1([(0, 0, 10, 10)], [(0, 0, 10, 5)]) == pytest.approx(2 / 3)
    assert zone_iou([(0, 0, 10, 10)], [(0, 0, 10, 5)]) == pytest.approx(0.5)
    assert zone_f1([], [(0, 0, 10, 5)]) == 0.0


def test_best_annotator_takes_the_highest_value():
    zones = {0: [(0, 0, 10, 10)], 1: [(0, 0, 10, 5)]}
    assert best_annotator(zone_f1, [(0, 0, 10, 5)], zones) == pytest.approx(1.0)


def test_auroc_with_ties():
    assert auroc([1, 1], [1, 1]) == 0.5
    assert auroc([2, 3], [0, 1]) == 1.0
    assert auroc([0, 3], [1, 2]) == 0.5


def test_interval_draws_whole_groups():
    # ten questions with 50 equal rows each: rows are no independent evidence
    values, groups = np.repeat(np.arange(10) % 2, 50), np.repeat(np.arange(10), 50)
    mean, low, high = interval(values, groups)
    assert mean == 0.5 and high - low > 0.4
    _, low, high = interval(values)
    assert high - low < 0.1


def test_overlap_of_many_boxes_equals_the_overlap_of_single_boxes():
    rng = np.random.default_rng(3)

    def boxes(n):
        corner = rng.uniform(0, 80, (n, 2))
        return [tuple(b) for b in np.hstack([corner, corner + rng.uniform(1, 40, (n, 2))])]

    for zone in ([], boxes(1), boxes(4)):                          # the boxes of a zone may overlap
        single = boxes(6)
        assert np.allclose(overlaps(single, zone), [areas([b], zone)[2] for b in single])


def test_every_question_counts_the_same_no_matter_how_many_pages_it_has():
    values, questions = [1.0] + [0.0] * 9, [7] + [3] * 9
    assert per_question(values, questions).tolist() == [0.0, 1.0]
    assert interval(values, questions)[0] == 0.5
