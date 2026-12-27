"""Looking at a page: the text of a marked place, places of image vectors, nothing left to look at."""

import numpy as np
import pytest
from samples import PAGE

from evidence_rag.bm25 import BM25
from evidence_rag.boxes import Mark
from evidence_rag.evidence import Asked, Finder, PagePictures
from evidence_rag.late import TokenIndex, Tokens
from evidence_rag.search import examine, positions
from evidence_rag.signals import UnitIndex
from evidence_rag.vision import places, plan


def finder():
    none = TokenIndex.build([Tokens(np.zeros((0, 4), np.float32), np.zeros((0, 2), int))])
    return Finder(UnitIndex([PAGE]), none)


def test_a_table_row_brings_its_caption_and_its_head():
    text = finder().text(0, Mark((50, 180, 550, 200), [4]))
    assert text == "Table 4: Torque of the bolts\nBolt | Torque\nM10 | 49 Nm"


def test_nothing_is_added_twice():
    text = finder().text(0, Mark((50, 120, 550, 200), [1, 2, 3, 4]))
    assert text.count("Table 4") == 1 and text.count("Bolt | Torque") == 1


def test_a_paragraph_stays_as_it_is():
    assert finder().text(0, Mark((50, 50, 550, 90), [0])) == PAGE.blocks[0].text


def picture_index(vectors):
    """An index with one page: three words of the prompt, then the image vectors."""
    spans = np.zeros((3 + vectors, 2), int)
    spans[3:, 0], spans[3:, 1] = np.arange(vectors), np.arange(vectors) + 1
    return TokenIndex.build([Tokens(np.ones((3 + vectors, 4), np.float32), spans)])


@pytest.mark.parametrize("points", [(612, 792), (595.276, 841.89), (576.5, 744), (792, 612)])
def test_image_vectors_get_the_places_of_the_picture_that_was_read(points):
    # the picture has whole pixels; page sizes near a limit would otherwise get another number of tiles
    pixels = [int(np.ceil(side * (200 / 72))) for side in points]
    many = len(places(plan(*pixels, 2048)))
    vectors, area = PagePictures(picture_index(many), [points], 2048).page(0)
    assert len(vectors) == len(area) == many - 64                     # without the overview tile
    with pytest.raises(ValueError, match="places"):
        PagePictures(picture_index(many - 64), [points], 2048).page(0)


def test_nothing_is_found_if_every_page_is_hidden():
    asked = Asked("torque", "torque", np.zeros((1, 4), np.float32))
    raw = {"bm25": np.array([-np.inf])}
    chosen, signals, found = examine(asked, raw, BM25(["torque"]), finder(), np.zeros((1, 2), int))
    assert len(chosen) == 0 and signals == {} and found == []


def test_positions_of_pages():
    from evidence_rag.data import Page
    pages = [Page(5, "b", 0, ""), Page(6, "b", 10, ""), Page(7, "a", 2, "")]
    assert positions(pages).tolist() == [[1, 0], [1, 10], [0, 2]]
