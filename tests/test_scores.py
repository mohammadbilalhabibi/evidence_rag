"""Saved tables are only used with the code, pages and questions that made them."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import common, translate


@pytest.fixture
def cache(tmp_path, monkeypatch):
    questions = [SimpleNamespace(text={"en": "How tight?", "de": "Wie fest?"})]
    for module in (common, translate):
        monkeypatch.setattr(module, "CACHE", tmp_path)
        monkeypatch.setattr(module, "load_questions", lambda name: questions)
    monkeypatch.setattr(common, "index_folder", lambda name, system: tmp_path / name / "index" / system)
    common.table_state.cache_clear()
    yield tmp_path, questions
    common.table_state.cache_clear()


def save(name, system, language):
    path = common.score_file(name, system, language)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.ones((1, 2)))
    path.with_suffix(".txt").write_text(common.table_state(name, system, language))


def test_a_score_table_of_other_pages_is_refused(cache):
    folder = cache[0] / "hr" / "index" / "e5"
    folder.mkdir(parents=True)
    (folder / "made_from.json").write_text("old texts")
    save("hr", "e5", "en")
    assert common.table("hr", "e5", "en").shape == (1, 2)
    (folder / "made_from.json").write_text("new texts")
    common.table_state.cache_clear()
    with pytest.raises(SystemExit, match="run experiments.scores again"):
        common.table("hr", "e5", "en")


def test_a_table_without_a_note_is_refused(cache):
    save("hr", "colbert512_given", "en")
    common.score_file("hr", "colbert512_given", "en").with_suffix(".txt").unlink()
    with pytest.raises(SystemExit):
        common.table("hr", "colbert512_given", "en")


def test_old_translations_are_refused(cache):
    folder, questions = cache
    path = folder / "hr" / "questions_de_en.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(["How firm?"]))                              # as it was saved before
    with pytest.raises(SystemExit, match="older than the code"):
        translate.questions_in("hr", "de_en", questions)
    path.write_text(json.dumps({"made_from": translate.made_from(questions), "texts": ["How firm?"]}))
    assert translate.questions_in("hr", "de_en", questions) == ["How firm?"]
    questions[0].text["de"] = "Wie stark?"
    with pytest.raises(SystemExit):
        translate.questions_in("hr", "de_en", questions)
