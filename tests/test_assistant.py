"""The language model may fail; the page with its box is still shown and no program is left behind."""

import numpy as np
import pytest

from evidence_rag import answer, assistant
from evidence_rag.assistant import Assistant, Place, Reply
from evidence_rag.boxes import Mark
from evidence_rag.evidence import Found


class Library:
    class find:                                            # noqa: N801
        text = staticmethod(lambda page, mark: "Use 45 Nm.")


def reply(marks):
    place = Place(0, 0.9, Found(0, np.zeros(0), np.zeros(0), marks))
    return Reply("How tight?", "en", "How tight?", 0.5, [place])


def helper(ask):
    it = object.__new__(Assistant)
    it.may_refuse = True
    it.writer, it.support = type("Model", (), {"ask": staticmethod(ask)}), None
    return it


def test_a_broken_language_model_does_not_hide_the_page():
    def ask(*_, **__):
        raise ConnectionRefusedError
    r = reply([Mark((0, 0, 1, 1), [0])])
    helper(ask).write(r, Library)
    assert r.found and r.trouble and not r.sentences


def test_nothing_is_asked_without_a_marked_place():
    r = reply([])
    helper(lambda *_, **__: pytest.fail("asked")).write(r, Library)
    assert r.refused and not r.sentences


def test_a_program_that_does_not_start_is_stopped(monkeypatch):
    stopped = []

    class Process:
        returncode = None

        def __init__(self, *_, **__):
            pass

        def poll(self):
            return None

        def terminate(self):
            stopped.append(True)

        def wait(self, seconds):
            return 0
    monkeypatch.setattr(answer, "server_program", lambda: "llama-server")
    monkeypatch.setattr(answer.subprocess, "Popen", Process)
    monkeypatch.setattr(answer.Writer, "wait", lambda self: (_ for _ in ()).throw(RuntimeError("too slow")))
    with pytest.raises(RuntimeError, match="too slow"):
        with answer.Writer():
            pass
    assert stopped == [True]


def test_the_language_can_be_given():
    it = object.__new__(Assistant)
    it.reader = None
    it.translator = type("T", (), {"translate": staticmethod(lambda texts: ["profits"])})
    vectors = type("V", (), {"vectors": np.zeros((1, 2))})
    it.text = type("M", (), {"encode": staticmethod(lambda *_: [vectors])})
    it.sentences = type("M", (), {"encode": staticmethod(lambda *_: np.zeros((1, 2)))})
    assert assistant.language_of("2022 EU Unternehmensgewinne") == "en"        # no hint in such a short text
    assert it.understand("2022 EU Unternehmensgewinne", "de")[1].english == "profits"
