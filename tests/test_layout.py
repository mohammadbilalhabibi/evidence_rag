"""Blocks of synthetic pages: paragraphs, columns, tables, charts and the traps between them."""

import pypdfium2.raw as raw
import pytest

from evidence_rag.layout import Block, in_order, layout, load_layouts, paragraphs, save_layouts
from evidence_rag.pdftext import Frame, Piece
from evidence_rag.regions import Drawing, drawings, merge_overlapping, stacked, table_rows

LINE = "This is a line of a paragraph that is long enough"


def test_lines_become_paragraphs(make_page):
    page = make_page([(LINE, 50, 700), (LINE, 50, 686), (LINE, 50, 672), (LINE, 50, 630), (LINE, 50, 616)])
    blocks = layout(page).blocks
    assert [len(b.lines) for b in blocks] == [3, 2]
    assert all(b.kind == "text" for b in blocks)


def test_text_without_height_does_not_stop_the_reading():
    flat = [Piece("flat", (50, y, 200, y + high), 12) for y, high in ((100, 12), (120, 0), (140, 12))]
    assert "flat" in " ".join(b.text for b in paragraphs(flat))


def test_a_slightly_wider_gap_starts_a_new_paragraph(make_page):
    # 14 points between lines, 20 between paragraphs: far less than an empty line
    heights = [700, 686, 672, 652, 638, 624, 604, 590, 576]
    blocks = layout(make_page([(LINE, 50, y) for y in heights])).blocks
    assert [len(b.lines) for b in blocks] == [3, 3, 3]


def test_list_items_are_separate_blocks(make_page):
    lines = ["The following tools are needed for this work:", "1. A torque wrench with a range from",
             "    10 to 60 Nm", "2. A feeler gauge", "3. A clean cloth"]
    blocks = layout(make_page([(t, 50 if t[0] != " " else 62, 700 - 14 * i)
                               for i, t in enumerate(lines)])).blocks
    assert [b.text for b in blocks] == [lines[0], "1. A torque wrench with a range from 10 to 60 Nm",
                                        lines[3], lines[4]]


def test_a_number_inside_a_sentence_does_not_start_a_list_item(make_page):
    # the line before fills the whole width and does not end with a full stop
    page = make_page([("The torque of the bolts in row number", 50, 700),
                      ("4) must be checked again today", 50, 686)])
    assert len(layout(page).blocks) == 1


def test_two_columns_stay_apart(make_page):
    left = [("Left column text here", 50, 700 - 14 * i) for i in range(4)]
    right = [("Right column text", 320, 700 - 14 * i) for i in range(4)]
    blocks = layout(make_page(left + right)).blocks
    assert len(blocks) == 2 and "Right" not in blocks[0].text


def test_split_word_is_joined_but_a_dash_is_kept(make_page):
    page = make_page([("The hydraulic pres-", 50, 700), ("sure is 3000 psi, see table 4-", 50, 686),
                      ("12 below", 50, 672)])
    assert layout(page).blocks[0].text == "The hydraulic pressure is 3000 psi, see table 4- 12 below"


def grid(left, bottom, widths, heights):
    """Lines of a table; returns them as thin rectangles."""
    width, height = sum(widths), sum(heights)
    across = [(left, bottom + sum(heights[:i]), width, 0.7) for i in range(len(heights) + 1)]
    down = [(left + sum(widths[:i]), bottom, 0.7, height) for i in range(len(widths) + 1)]
    return across + down


def test_ruled_table_has_one_row_per_ruled_line(make_page):
    # the middle row has two text lines, but it is one row
    texts = [("Bolt", 60, 706), ("Torque", 210, 706), ("Rotor head", 60, 682), ("bolts, upper", 60, 668),
             ("45 Nm", 210, 675), ("Cover bolts", 60, 646), ("8 Nm", 210, 646)]
    page = make_page(texts, grid(50, 640, [150, 100], [20, 36, 20]))
    table = [b for b in layout(page).blocks if b.kind == "table"]
    assert len(table) == 1
    assert table[0].text.split("\n") == ["Bolt | Torque", "Rotor head bolts, upper | 45 Nm",
                                         "Cover bolts | 8 Nm"]
    assert [b[3] - b[1] for b in table[0].lines] == pytest.approx([20, 36, 20], abs=1)
    assert all(b[0] < 52 and b[2] > 298 for b in table[0].lines)            # each row has the full width


def test_a_line_between_two_words_makes_two_cells(make_page):
    # the number of a step and its text stand close together, only the drawn line separates them
    rows = [("5 Set the tip temperature of the tool to 700 degrees", 58, 706),
            ("6 Clean the tip and tin it if a tip is installed", 58, 681),
            ("7 Loosen the screw and remove the tip with the pad", 58, 656)]
    page = make_page(rows, grid(50, 650, [16.5, 350], [25, 25, 25]))
    table = [b for b in layout(page).blocks if b.kind == "table"]
    assert len(table) == 1
    assert table[0].text.split("\n")[1] == "6 | Clean the tip and tin it if a tip is installed"


def test_columns_with_lines_are_a_table_even_if_their_cells_have_many_lines(make_page):
    left = [(f"Item {i}", 58, 706 - 60 * i) for i in range(3)]
    right = [("Remove the spilled fluid with fresh water at once", 130, 706 - 12 * i) for i in range(15)]
    page = make_page(left + right, [(50, 530, 0.7, 190), (122, 530, 0.7, 190), (420, 530, 0.7, 190),
                                    (50, 720, 370, 0.7), (50, 530, 370, 0.7)])
    blocks = layout(page).blocks
    assert [b.kind for b in blocks] == ["table"] and len(blocks[0].lines) == 15


def test_a_box_with_a_double_edge_is_no_table(make_page):
    text = [("The number of days counts from the first day of the work", 58, 706 - 12 * i) for i in range(15)]
    page = make_page(text, [(50, 530, 0.7, 190), (372, 530, 0.7, 190), (380, 530, 0.7, 190),
                            (50, 720, 330, 0.7), (50, 530, 330, 0.7)])
    assert "table" not in [b.kind for b in layout(page).blocks]


def test_text_that_runs_across_the_lines_is_no_table(make_page):
    text = [("Remove the spilled fluid with fresh water before the next step", 58, 706 - 12 * i)
            for i in range(15)]
    page = make_page(text, [(50 + 74 * i, 530, 0.7, 190) for i in range(6)])
    assert "table" not in [b.kind for b in layout(page).blocks]


def stroke(page, start, end, thick, cap=0):
    """Draws one line, as thick as wanted."""
    path = raw.FPDFPageObj_CreateNewPath(*start)
    raw.FPDFPath_LineTo(path, *end)
    raw.FPDFPageObj_SetStrokeWidth(path, thick)
    raw.FPDFPageObj_SetLineCap(path, cap)
    raw.FPDFPageObj_SetStrokeColor(path, 0, 0, 0, 255)
    raw.FPDFPath_SetDrawMode(path, 0, True)
    raw.FPDFPage_InsertObject(page, path)
    raw.FPDFPage_GenerateContent(page)


def test_a_short_and_thick_line_is_the_edge_of_a_table_and_not_a_large_area(make_page):
    page = make_page([("Bolt", 60, 700)])
    stroke(page, (100, 650), (101, 650), 200)                      # looks like a vertical line of 200 points
    stroke(page, (300, 650), (300, 550), 2)
    stroke(page, (300, 500), (400, 500), 2, cap=2)
    boxes = [d.box for d in drawings(page, Frame(page))]
    assert boxes[0] == pytest.approx((100, 50, 101, 250), abs=0.1)
    assert boxes[1] == pytest.approx((299, 150, 301, 250), abs=0.1)
    assert boxes[2] == pytest.approx((299, 299, 401, 301), abs=0.1)        # square ends stand out


def test_a_long_table_with_full_sentences_keeps_its_outer_rows(make_page):
    heights, uses = [30] * 14, "Sealing of gaps and holes before the aircraft is stored"
    words = [t for i in range(14) for t in ((f"Item {i}", 52, 705 - 30 * i), (f"P-W-{i}", 122, 705 - 30 * i),
                                           (uses, 202, 705 - 30 * i))]
    page = make_page(words, grid(50, 300, [70, 80, 330], heights))
    table = [b for b in layout(page).blocks if b.kind == "table"]
    assert len(table) == 1 and len(table[0].lines) == 14
    assert table[0].text.split("\n")[0] == f"Item 0 | P-W-0 | {uses}"


def test_table_without_lines_between_the_rows_uses_the_text_lines(make_page):
    texts = [(t, x, 700 - 16 * i) for i in range(6)
             for t, x in ((f"Part {i}", 60), (f"{i}2 kg", 180), (f"{i}5 Nm", 280))]
    page = make_page(texts, grid(50, 610, [300], [106]))
    table = [b for b in layout(page).blocks if b.kind == "table"]
    assert len(table) == 1 and len(table[0].lines) == 6
    assert table[0].text.split("\n")[2] == "Part 2 | 22 kg | 25 Nm"
    assert all(a[3] == b[1] for a, b in zip(table[0].lines, table[0].lines[1:]))       # no holes between rows


def test_overlapping_lines_never_give_rows_without_height():
    """Turned labels in a chart overlap the lines beside them; every row must still have an area."""
    items = [Piece(text, box, 8.0) for text, box in (
        ("2005", (60, 100, 80, 108)), ("a tall label", (90, 104, 98, 170)), ("2006", (60, 112, 80, 120)),
        ("2007", (60, 124, 80, 132)))]
    rows, boxes, _ = table_rows((50, 95, 300, 180), items, [])
    assert sum(len(cell) for row in rows for cell in row) == 4 and len(rows) == len(boxes)
    assert all(y1 - y0 >= 2 for _, y0, _, y1 in boxes)
    assert all(a[3] == b[1] for a, b in zip(boxes, boxes[1:]))                   # no gaps, no overlaps


def test_a_cell_colored_line_by_line_is_one_row():
    grey = (200, 200, 200)
    stripes = [Drawing((50, 100 + 12 * i, 300, 112 + 12 * i), False, grey) for i in range(4)]
    below = Drawing((50, 149, 300, 170), False, grey)                      # after a white gap: a new row
    assert [d.box for d in stacked([*stripes, below])] == [(50, 100, 300, 148), (50, 149, 300, 170)]


def test_only_the_chart_inside_a_text_box_is_a_figure(make_page):
    text = [(LINE, 60, 700 - 14 * i) for i in range(8)]
    bars = [(100 + 60 * i, 400, 40, 80 + 10 * i) for i in range(5)] + [(90, 398, 330, 2)]
    page = make_page(text, [(50, 380, 400, 340, (225, 235, 245)), *bars])
    blocks = layout(page).blocks
    assert sorted(b.kind for b in blocks) == ["figure", "text"]
    figure = next(b for b in blocks if b.kind == "figure")
    assert figure.box[1] > 800 - 560 and LINE not in figure.text


def test_bars_and_their_labels_are_one_figure(make_page):
    bars = [(100 + 60 * i, 300, 40, 50 + 30 * i) for i in range(5)]
    base = [(90, 298, 330, 2)]
    page = make_page([("2019", 105, 310), ("2020", 165, 310), (LINE, 50, 700)], bars + base)
    figures = [b for b in layout(page).blocks if b.kind != "text"]
    assert len(figures) == 1 and "2019" in figures[0].text and "2020" in figures[0].text
    x0, y0, x1, y1 = figures[0].box                        # the page is 800 points high
    assert x0 <= 100 and x1 >= 380 and y0 <= 800 - 470 and y1 >= 800 - 300


def test_axis_numbers_beside_a_chart_belong_to_it(make_page):
    bars = [(100 + 60 * i, 300, 40, 150) for i in range(5)] + [(90, 298, 330, 2)]
    axis = [(str(10 * i), 68, 300 + 25 * i, 8) for i in range(6)]
    page = make_page(axis + [(LINE, 50, 700)], bars)
    figure = [b for b in layout(page).blocks if b.kind != "text"]
    assert len(figure) == 1 and figure[0].box[0] < 72 and "50" in figure[0].text
    assert LINE not in figure[0].text


def test_coloured_box_around_text_is_not_a_figure(make_page):
    lines = [(LINE, 60, 700 - 14 * i) for i in range(5)]
    page = make_page(lines, [(50, 630, 320, 90)])
    assert [b.kind for b in layout(page).blocks] == ["text"]


def test_white_shapes_behind_text_are_invisible(make_page):
    # without the check for white, the text above the chart would become a part of it
    white = [(50, 640 - 60 * i, 400, 62, (255, 255, 255)) for i in range(4)]
    bars = [(100 + 60 * i, 300, 40, 150) for i in range(5)] + [(90, 298, 330, 2)]
    page = make_page([("Short text", 50, 690), ("More text", 50, 600)], white + bars)
    figure = [b for b in layout(page).blocks if b.kind != "text"]
    assert len(figure) == 1 and figure[0].box[1] > 800 - 470


def test_page_background_is_ignored(make_page):
    page = make_page([(LINE, 50, 700)], [(0, 0, 600, 800)])
    assert [b.kind for b in layout(page).blocks] == ["text"]


def test_a_drawing_that_fills_the_page_is_a_figure(make_page):
    page = make_page([("Figure 3. Landing gear", 50, 20)], size=(612, 792), images=[(30, 60, 560, 700)])
    assert [b.kind for b in layout(page).blocks].count("figure") == 1


def test_the_scan_behind_running_text_is_not_a_figure(make_page):
    lines = [("The mechanic checks the pressure before every flight of the day", 50, 700 - 14 * i, 10)
             for i in range(12)]
    page = make_page(lines, size=(612, 792), images=[(0, 0, 612, 792)])
    assert {b.kind for b in layout(page).blocks} == {"text"}


def test_figure_stands_between_its_neighbours():
    text = [Block("a", (0, 0, 9, 9), "text", 9, []), Block("b", (0, 90, 9, 99), "text", 9, [])]
    figure = Block("f", (0, 20, 9, 80), "figure", 9, [])
    assert [b.text for b in in_order(text, [figure])] == ["a", "f", "b"]


def test_merging_continues_until_nothing_overlaps():
    # the first two boxes only touch each other through the third one
    assert merge_overlapping([(0, 0, 4, 4), (6, 0, 9, 4), (3, 1, 7, 2)]) == [(0, 0, 9, 4)]


def test_save_and_load(make_page, tmp_path):
    pages = [layout(make_page([(LINE, 50, 700)]))]
    save_layouts(tmp_path / "x.gz", pages)
    assert load_layouts(tmp_path / "x.gz") == pages
