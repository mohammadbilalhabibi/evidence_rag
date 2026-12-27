"""The sentence below a prepared example has to say what really happened."""

from types import SimpleNamespace

import pytest

from evidence_rag.data import Label, Page, Question
from experiments.prepared import FALSE_SENTENCE, GROUPS, end_of, note, notice
from experiments.report import MISSED

LIBRARY = SimpleNamespace(pages=[Page(70 + i, "manual_1", i, "") for i in range(5)])
QUESTION = Question(0, {"en": "How tight?"}, {}, [], "", [], "45 Nm", [], {72: Label(2, ["Text"])})


def said(end: str, f1: float, page: int | None, situation: str = "complete") -> str:
    return note(end, f1, page, situation, QUESTION, LIBRARY)


def test_a_right_page_with_a_wrong_mark_is_not_called_a_wrong_page():
    text = said("wrong place", 0.21, 2)
    assert "The page is right, but the mark is not" in text and "0.21" in text


def test_a_wrong_page_names_the_pages_that_people_marked():
    assert said("wrong place", 0.0, 4).endswith("People marked: manual 1, page 3.")


@pytest.mark.parametrize("end", GROUPS)
def test_every_kind_of_end_has_a_sentence(end: str):
    assert said(end, 0.5, None if "not found" in end else 0).endswith(".")


def test_the_sentence_names_what_was_really_hidden():
    assert "all documents with the answer" in said("rightly not found", 0.0, None, "topic missing")
    assert "their neighbours" in said("rightly not found", 0.0, None, "proof missing")


def test_the_sentence_tells_that_a_relative_stayed_visible():
    pages = SimpleNamespace(pages=[Page(0, "TO_00-25-172CL-1", 0, ""), Page(1, MISSED, 0, "")])
    one, both = ([Question(0, {}, {}, [], "", [], "", [], {pid: Label(2, ["Text"]) for pid in pids})
                  for pids in ([0], [0, 1])])
    text, normal = (note("rightly not found", 0.0, None, "topic missing", q, pages) for q in (one, both))
    assert "a relative stayed visible" in text and "and their relatives" not in text
    assert "and their relatives were removed" in normal


@pytest.mark.parametrize("proven", [True, False])
def test_the_notice_names_the_false_sentence_only_if_it_is_shown(proven: bool):
    measured = {"right place": [0.32], "wrong place": [0.38], "not found": [0.3]}
    text = notice(measured, [{"text": f"{FALSE_SENTENCE} hot refueling", "reply": 0}],
                  [{"sentences": [{"proven": proven}]}])
    assert "32 ended at the right place, 38 ended at a wrong place, 30 ended with" in text
    assert (FALSE_SENTENCE in text) == proven and "not about the short answer" in text


@pytest.mark.parametrize("found, hidden, end", [
    (True, True, "wrongly answered"), (False, True, "rightly not found"),
    (False, False, "wrongly not found")])
def test_ends_without_a_box_to_compare(found: bool, hidden: bool, end: str):
    assert end_of(SimpleNamespace(found=found), QUESTION, LIBRARY, hidden) == (end, 0.0)
