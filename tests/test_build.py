"""Saved intermediate results must never be used for other documents or other code."""

import numpy as np
import pytest

from evidence_rag import build, pages
from evidence_rag.build import claim
from evidence_rag.data import Page
from evidence_rag.late import TokenIndex, Tokens


def test_an_index_of_other_texts_is_refused(tmp_path):
    claim(tmp_path / "index", {"texts": "abc"})
    claim(tmp_path / "index", {"texts": "abc"})                       # the same again is fine
    with pytest.raises(SystemExit, match="other texts"):
        claim(tmp_path / "index", {"texts": "xyz"})


def test_a_finished_index_without_a_note_is_refused(tmp_path):
    np.save(tmp_path / "starts.npy", np.zeros(1))
    with pytest.raises(SystemExit, match="Delete this folder"):
        claim(tmp_path, {"texts": "abc"})


def test_page_images_of_other_pages_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "CACHE", tmp_path)
    some = [Page(0, "a", 0, ""), Page(1, "a", 1, "")]
    with pytest.raises(SystemExit, match="not read yet"):
        build.open_images("mine", some, 1024)
    folder = build.index_folder("mine", "vision1024")
    claim(folder, build.picture_note(some, 1024) | {"network": "tile.xml"})
    TokenIndex.create(folder, some, lambda part: [Tokens(np.ones((2, 4)), np.zeros((2, 2))) for _ in part])
    assert len(build.open_images("mine", some, 1024).starts) == 3
    with pytest.raises(SystemExit, match="other pages"):
        build.open_images("mine", some[:1], 1024)


def test_the_layout_is_made_again_if_the_documents_change(tmp_path, monkeypatch, make_page):
    monkeypatch.setattr(pages, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(pages, "DATA", tmp_path)
    folder = tmp_path / "mine" / "pdfs"
    folder.mkdir(parents=True)
    make_page([("Old text", 50, 700)]).pdf.save(folder / "a.pdf")
    one = [Page(0, "a", 0, "")]
    assert pages.layouts("mine", one)[0].blocks[0].text == "Old text"
    make_page([("New text", 50, 700)]).pdf.save(folder / "b.pdf")
    two = [*one, Page(1, "b", 0, "")]
    assert [p.blocks[0].text for p in pages.layouts("mine", two)] == ["Old text", "New text"]


def test_only_documents_without_any_text_are_refused(tmp_path, monkeypatch, make_page):
    monkeypatch.setattr(pages, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(build, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(pages, "DATA", tmp_path)

    class Model:                                                      # one vector per page, no network
        def __init__(self, threads):
            pass

        def encode(self, texts, *_, **__):
            return [Tokens(np.ones((1, 4)), np.zeros((1, 2))) for _ in texts]
    monkeypatch.setattr(build, "TextModel", Model)
    folder = tmp_path / "mine" / "pdfs"
    folder.mkdir(parents=True)
    make_page([], images=[(50, 300, 400, 300)]).pdf.save(folder / "a.pdf")            # only a picture
    with pytest.raises(SystemExit, match="No page has a text layer"):
        build.text_index("mine", [Page(0, "a", 0, "")])
    make_page([("Use 45 Nm.", 50, 700)]).pdf.save(folder / "b.pdf")
    both = [Page(0, "a", 0, ""), Page(1, "b", 0, "")]
    assert len(build.text_index("mine", both).starts) == 3             # the picture page keeps its place
