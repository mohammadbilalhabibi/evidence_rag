"""Positions of text on the page, with the traps: rotated pages, cropped pages, sideways text."""

import numpy as np
import pytest

from evidence_rag.data import Label
from evidence_rag.layout import layout
from evidence_rag.pages import human_boxes
from evidence_rag.pdftext import Frame, characters, pieces, readable


def ink(page, scale=1.0):
    """Box of everything dark in the rendered page: what a person really sees."""
    image = page.render(scale=scale, grayscale=True).to_numpy()
    image = image[..., 0] if image.ndim == 3 else image
    rows, cols = np.where(image < 128)
    return cols.min() / scale, rows.min() / scale, (cols.max() + 1) / scale, (rows.max() + 1) / scale


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("crop", [None, (50, 100, 550, 760)])
def test_box_lies_on_the_visible_text(make_page, rotation, crop):
    page = make_page([("Torque 45 Nm", 100, 600, 20)], rotation=rotation, crop=crop)
    frame = Frame(page)
    assert (frame.width, frame.height) == pytest.approx(page.get_size())
    found = pieces(page, frame)
    seen = ink(page, 2.0)
    x0 = min(p.box[0] for p in found)
    y0 = min(p.box[1] for p in found)
    x1 = max(p.box[2] for p in found)
    y1 = max(p.box[3] for p in found)
    assert "".join(p.text for p in found).replace(" ", "") == "Torque45Nm"
    assert x0 <= seen[0] + 1 and y0 <= seen[1] + 1 and x1 >= seen[2] - 1 and y1 >= seen[3] - 1
    assert (x1 - x0) * (y1 - y0) < 3 * (seen[2] - seen[0]) * (seen[3] - seen[1])


@pytest.mark.parametrize("for_all, for_one", [
    (b"/MediaBox [0 0 684 864]", b"/CropBox [36 36 648 828]"),
    (b"/CropBox [36 36 648 828]", b"/MediaBox [0 0 684 864]"),
    (b"/MediaBox [0 0 792 712]", b""), (b"/MediaBox [0 0 684 864] /CropBox [36 36 648 828] /Rotate 90", b"")])
def test_page_sizes_that_are_named_once_for_all_pages(make_inherited_page, for_all, for_one):
    page = make_inherited_page(for_all, for_one)
    frame = Frame(page)
    assert (frame.width, frame.height) == pytest.approx(page.get_size())
    found, seen = pieces(page, frame), ink(page, 2.0)
    box = (min(p.box[0] for p in found), min(p.box[1] for p in found),
           max(p.box[2] for p in found), max(p.box[3] for p in found))
    assert box[0] <= seen[0] + 1 and box[1] <= seen[1] + 1
    assert box[2] >= seen[2] - 1 and box[3] >= seen[3] - 1
    assert (box[2] - box[0]) * (box[3] - box[1]) < 3 * (seen[2] - seen[0]) * (seen[3] - seen[1])


@pytest.mark.parametrize("turn", [0, 90, 180, 270])
def test_the_whole_sheet_is_known_even_if_its_size_is_named_once(make_inherited_page, turn):
    whole, seen, turned = b"/MediaBox [0 0 684 864]", b"/CropBox [36 46 648 828]", b" /Rotate %d" % turn
    expected = Frame(make_inherited_page(b"", whole + seen + turned)).cut
    assert expected == {0: (36, 36), 90: (46, 36), 180: (36, 46), 270: (36, 36)}[turn]
    for for_all, for_one in ((whole, seen + turned), (whole + seen + turned, b"")):
        page = make_inherited_page(for_all, for_one)
        size, before = page.get_size(), page.get_bbox()
        assert Frame(page).cut == expected
        assert page.get_size() == size and page.get_bbox() == before           # the page is as before


def test_text_in_the_cut_off_margin_is_skipped(make_page):
    page = make_page([("Old header 99 Nm", 60, 780), ("Torque 45 Nm", 100, 600), ("left", 10, 400)],
                     crop=(50, 100, 550, 760))
    assert [p.text for p in pieces(page, Frame(page))] == ["Torque 45 Nm"]


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_human_boxes_on_the_whole_sheet_move_to_the_visible_page(make_page, rotation):
    # the data set shows the whole sheet of paper; a PDF viewer shows only the part inside the crop box
    text = [("Torque 45 Nm", 100, 600, 20)]
    sheet = ink(make_page(text, rotation=rotation), 200 / 72)         # what a person marks, in points
    label = Label(2, [], {1: [tuple(v * 200 / 72 for v in sheet)]})
    page = make_page(text, rotation=rotation, crop=(50, 100, 550, 760))
    assert human_boxes(label, layout(page))[1][0] == pytest.approx(ink(page, 200 / 72), abs=1)


def test_words_keep_their_spaces_and_table_cells_are_separate(make_page):
    page = make_page([("Bolt size", 50, 700), ("Torque", 300, 700), ("M8", 50, 680), ("25 Nm", 300, 680)])
    assert [p.text for p in pieces(page, Frame(page))] == ["Bolt size", "Torque", "M8", "25 Nm"]


def test_sideways_text_stays_together(make_page):
    page = make_page([("Pressure", 100, 300, 14, 90), ("Normal line", 200, 300)])
    found = pieces(page, Frame(page))
    assert [p.text for p in found] == ["Pressure", "Normal line"]
    assert found[0].turned and not found[1].turned
    assert found[0].box[3] - found[0].box[1] > 3 * (found[0].box[2] - found[0].box[0])


def test_two_letters_in_one_shape_do_not_split_the_line(ligature_page):
    frame = Frame(ligature_page)
    letters = characters(ligature_page, frame)
    assert letters[0][1] == letters[1][1]                  # the trap: T and h have the same box
    assert [p.text for p in pieces(ligature_page, frame)] == ["This chapter"]


def test_letter_shapes_become_letters():
    assert readable("\ud835\udc65 = 5, de\ufb01ned, 10\u00b2") == "x = 5, defined, 10\u00b2"


def test_text_outside_its_clip_window_is_skipped(make_page):
    page = make_page([("Hidden words and visible words", 50, 700)], clip=(145, 690, 400, 720))
    seen = ink(page, 2.0)
    assert seen[0] >= 145                                  # nobody can see the first words
    found = pieces(page, Frame(page))
    assert [p.text for p in found] == ["visible words"]
    assert abs(found[0].box[0] - seen[0]) < 8              # a cut letter stands before them
