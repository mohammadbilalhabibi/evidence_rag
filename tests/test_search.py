"""Small parts around the search: language, titles, own PDFs, pieces for the answer model."""

import numpy as np
import pytest

from evidence_rag.assistant import Place, readable_pieces
from evidence_rag.boxes import Mark
from evidence_rag.data import load_pages
from evidence_rag.evidence import Found
from evidence_rag.language import language_of
from evidence_rag.search import document_titles


@pytest.mark.parametrize("text, language", [
    ("What is the torque of the bolts?", "en"), ("Wie hoch ist das Drehmoment der Schrauben?", "de"),
    ("Drehmoment Schrauben Triebwerk prüfen", "de"), ("torque bolts engine", "en"),
    ("Welche Länder waren 2022 betroffen?", "de"), ("In was für einem Zustand war die Pumpe?", "de")])
def test_language_of_a_question(text, language):
    assert language_of(text) == language


def test_titles_are_readable():
    assert document_titles(["joint_employment_report_2025-KE0125018ENN"]) == {
        "joint_employment_report_2025-KE0125018ENN": "Joint employment report 2025"}
    assert document_titles(["TO_1-1-8"])["TO_1-1-8"] == "TO 1-1-8"


def test_own_pdfs_become_a_library(tmp_path, make_page):
    folder = tmp_path / "mine" / "pdfs"
    folder.mkdir(parents=True)
    page = make_page([("Some text", 50, 700)])
    for name in ("b", "a"):
        page.pdf.save(folder / f"{name}.pdf")
    assert [(p.pid, p.doc, p.number) for p in load_pages("mine", tmp_path)] == [(0, "a", 0), (1, "b", 0)]
    with pytest.raises(FileNotFoundError, match="own PDFs"):
        load_pages("nothing", tmp_path)


def place(chance, marks):
    return Place(0, chance, Found(0, np.zeros(0), np.zeros(0), [Mark((0, 0, 1, 1), [0])] * marks))


def test_the_answer_model_reads_the_best_page_and_other_good_pages():
    places = [place(0.8, 2), place(0.6, 1), place(0.2, 3)]
    assert readable_pieces(places, 0.5) == [(0, 0), (0, 1), (1, 0)]
    assert readable_pieces(places, 0.1, most=4) == [(0, 0), (0, 1), (1, 0), (2, 0)]
