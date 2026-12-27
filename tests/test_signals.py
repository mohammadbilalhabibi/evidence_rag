"""Units of a page and the numbers that describe how well they fit a question."""

import numpy as np
from samples import PAGE, block

from evidence_rag.layout import PageLayout
from evidence_rag.pages import page_text
from evidence_rag.signals import UnitIndex, covered, groups, image_signals, late_signals, page_signals, units


def test_units_are_paragraphs_and_table_rows_with_their_position_in_the_text():
    text, _ = page_text(PAGE)
    found = units(PAGE)
    assert [u.kind for u in found] == ["text", "text", "row", "row", "row", "text", "text"]
    assert all(text[u.span[0]:u.span[1]] == u.text for u in found)
    assert found[3].text == "M8 | 25 Nm" and found[3].box == (50, 160, 550, 180) and found[3].block == 2


def test_caption_and_note_belong_to_the_table():
    assert groups(PAGE) == [0, 2, 2, 2, 4]


def test_words_point_to_the_right_unit():
    index = UnitIndex([PAGE, PageLayout(600, 800, [block("Nothing about it here.", (50, 50, 550, 90))])])
    signals = index.word_signals("How many Nm for M8?", 0)
    assert signals["bm25"].argmax() == 3 and signals["cover"].argmax() == 3
    assert 0 <= signals["cover"].min() and signals["cover"].max() <= 1


def test_every_word_piece_is_credited_to_the_unit_it_comes_from():
    items = units(PAGE)
    vectors = np.eye(8, dtype=np.float32)[[0, 1, 2, 3]]
    spans = np.array([(0, 0), (4, 9), (items[3].span[0], items[3].span[0] + 2),
                      (items[6].span[0] + 3, items[6].span[0] + 5)])          # the first one is [CLS]
    found = late_signals(np.eye(8, dtype=np.float32)[[2, 2, 3]], vectors, spans, items)
    assert found["late_share"].argmax() == 3 and np.isclose(found["late_share"][3], 2 / 3)
    assert np.isclose(found["late_share"].sum(), 1) and np.isclose(found["late"][3], 2 / 3)


def test_text_below_a_heading_knows_the_heading():
    page = PageLayout(600, 800, [
        block("Landing gear", (50, 50, 200, 66)), block("Check the pressure before every flight. " * 4,
                                                        (50, 80, 550, 120)),
        block("Hydraulic pump", (50, 140, 200, 156)), block("Replace the seal when the oil leaks. " * 4,
                                                            (50, 170, 550, 210))])
    signals = page_signals(UnitIndex([page]), 0, "What must be done with the hydraulic pump?")
    assert signals["is_heading"].tolist() == [1, 0, 1, 0]
    assert signals["below_heading"].tolist() == [30, 1, 2, 1]
    assert signals["cover_heading"].argmax() == 3 and signals["cover_heading"][3] == signals["cover"][2]
    assert signals["cover_step"].tolist() == [-2, -1, 0, 1]


def test_places_of_the_picture_are_credited_to_the_unit_below_them():
    items = units(PAGE)
    area = np.array([(x / 8, y / 32, (x + 1) / 8, (y + 1) / 32) for y in range(32) for x in range(8)])
    vectors = np.tile(np.eye(4, dtype=np.float32)[0], (len(area), 1))
    row = int(170 / 800 * 32)                                                # the height of the row M8
    vectors[row * 8 + 2] = np.eye(4)[1]
    found = image_signals(np.eye(4, dtype=np.float32)[[1]], vectors, area, 600, 800, items)
    assert found["image"][3] == 1 and found["image_share"][3] >= 0.5
    assert found["image"][6] == 0 and found["image_share"][[0, 6]].sum() == 0
    assert np.isclose(found["image_share"].sum(), 1)


def test_marked_share_is_the_mean_over_the_annotators():
    zones = {0: [(50, 160, 550, 180)], 1: [(50, 160, 550, 200)]}
    assert np.allclose(covered(units(PAGE), zones), [0, 0, 0, 1, 0.5, 0, 0])


def test_all_signals_have_one_value_per_unit():
    index = UnitIndex([PAGE])
    signals = page_signals(index, 0, "How many Nm for the M10 bolt?")
    assert {len(v) for v in signals.values()} == {7}
    assert signals["asks_number"].all() and not signals["asks_picture"].any()
    assert signals["bm25_group"][1] == signals["bm25"][1:6].max()             # the caption knows its table
