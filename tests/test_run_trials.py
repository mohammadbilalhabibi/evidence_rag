"""The table behind every result: which pages can still be found, and what counts as right."""

from types import SimpleNamespace

import numpy as np
import pytest

from evidence_rag.data import Label, Page, Question
from evidence_rag.evidence import Asked, Finder
from evidence_rag.late import TokenIndex, Tokens
from evidence_rag.layout import Block, PageLayout
from evidence_rag.signals import UnitIndex
from experiments import trials

BOX = (50, 100, 550, 140)
TEXTS = [("manual", "Tighten the wheel bolts with a torque of 25 Nm."),
         ("manual", "Remove the cover of the pump."),
         ("manual", "A torque wrench is a tool for bolts."),
         ("report", "The torque of small bolts was measured.")]


class OnlyBestWords:
    """Marks the unit with the best word score and nothing else."""

    names, scale = ["bm25"], 1.0

    def shares(self, signals):
        return (signals[:, 0] == signals[:, 0].max()).astype(float)


@pytest.fixture
def table(monkeypatch):
    heading = Block("Chapter without any useful word", (50, 40, 550, 60), "text", 10.0, [(50, 40, 550, 60)])
    layouts = [PageLayout(600, 800, [heading, Block(text, BOX, "text", 10.0, [BOX])]) for _, text in TEXTS]
    pages = [Page(70 + i, doc, i % 3, text) for i, (doc, text) in enumerate(TEXTS)]
    marked = [tuple(v * 200 / 72 for v in BOX)]
    question = Question(0, {}, {}, [], "", [], "", [], {70: Label(2, ["Text"], {1: marked})})
    none = TokenIndex.build([Tokens(np.zeros((0, 4), np.float32), np.zeros((0, 2), int)) for _ in pages])
    monkeypatch.setattr(trials, "load_pages", lambda name: pages)
    monkeypatch.setattr(trials, "load_questions", lambda name: [question])
    monkeypatch.setattr(trials, "asked_questions", lambda *a, **k: [
        Asked("torque bolts", "torque bolts", np.zeros((1, 4), np.float32))])
    monkeypatch.setattr(trials, "table", lambda *a: np.array([[4.0, 1.0, 3.0, 2.0]]))
    find = Finder(UnitIndex(layouts), none)
    return SimpleNamespace(**trials.run("hr", "en", trials.SYSTEMS, find, lambda question: OnlyBestWords()))


def pages_in(table, situation):
    return set(table.page[table.situation == trials.SITUATIONS.index(situation)])


def test_hidden_pages_are_never_found(table):
    assert pages_in(table, "complete") == {0, 1, 2, 3}
    assert pages_in(table, "proof missing") == {2, 3}              # without the marked page and its neighbour
    assert pages_in(table, "topic missing") == {3}                 # the whole manual is gone


def test_only_the_marked_place_counts_as_right(table):
    first = table.place == 0
    assert table.page[first][0] == 0                               # the best page if everything is there
    right = table.labelled & (table.f1 > 0.8)
    assert right.sum() == 1 and right[(table.page == 0) & (table.situation == 0)].all()
    assert not table.labelled[table.situation > 0].any()
