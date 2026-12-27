"""The load of other programs decides whether a speed measurement counts."""

import pytest

from experiments.speed import busy, load_of_others, memory


def test_only_the_work_of_the_others_counts():
    # 10 seconds on 8 cores: 40 seconds of work, 32 of them are mine
    assert load_of_others((100, 5, 1000), (140, 37, 1080)) == pytest.approx(10)
    assert load_of_others((0, 0, 0), (30, 31, 80)) == 0              # clocks are not exact


def test_the_counters_of_this_computer_can_be_read():
    first, later = busy(), busy()
    assert 0 < first[1] <= first[0]
    assert later[2] > first[2]
    assert memory()["in memory"] > 0
