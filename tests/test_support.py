"""The test of the answer checker itself."""

import json

from samples import PAGE, block

from evidence_rag.layout import PageLayout
from experiments import support


def test_the_simple_pairs_are_counted_against_the_pass_mark():
    pairs = json.loads(support.PAIRS.read_text(encoding="utf-8"))
    truth = {(p["evidence"], p["sentence"]): p["follows"] for p in pairs}
    assert len(truth) == 30 and sum(truth.values()) == 10
    perfect = support.simple_pairs(lambda evidence, sentence: float(truth[evidence, sentence]))
    assert perfect == {"follow": 10, "follow, accepted": 10, "do not follow": 20,
                       "do not follow, accepted": 0, "passed": True}
    assert not support.simple_pairs(lambda *_: 0.9)["passed"]           # accepts everything
    assert not support.simple_pairs(lambda *_: 0.1)["passed"]           # accepts nothing


def test_the_right_source_is_the_text_that_people_marked():
    assert support.text_inside(PAGE, [(40, 158, 560, 182)]) == "M8 | 25 Nm"                 # one row
    assert support.text_inside(PAGE, [(0, 600, 10, 610)]) == ""
    lines = [(50, y, 550, y + 10) for y in range(100, 400, 10)]
    long = PageLayout(600, 800, [block("A long paragraph.", (50, 100, 550, 400), lines=lines)])
    assert support.text_inside(long, [(40, 100, 560, 130)]) == "A long paragraph."          # only its top


def test_an_interrupted_run_continues(tmp_path):
    asked = []

    def chance(source, claim):
        asked.append(claim)
        return 0.25
    for _ in range(2):                                                  # the second run asks nothing again
        ask = support.remembered(tmp_path / "support.jsonl", chance)
        assert [ask("a", "one"), ask("a", "two"), ask("a", "one")] == [0.25] * 3
    assert asked == ["one", "two"]


def test_a_long_source_is_read_to_its_end():
    source = "nothing here\n" * 300 + "The pump works at 3000 psi."
    seen = []

    def chance(part, claim):
        seen.append(len(part))
        return 0.9 if "3000 psi" in part else 0.1
    assert support.agreement(chance, source, "It works at 3000 psi.") == 0.9
    assert len(seen) == 4 and max(seen) <= 1000
    assert support.agreement(chance, "", "It works.") == 0.0
