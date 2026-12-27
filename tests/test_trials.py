"""Results that do not belong together must never be mixed without a message."""

import numpy as np
import pytest

from evidence_rag.boxes import BoxScorer
from experiments import boxes, state, trials


@pytest.fixture
def cache(tmp_path, monkeypatch):
    for module in (boxes, trials):
        monkeypatch.setattr(module, "CACHE", tmp_path)
    monkeypatch.setattr(state, "TRAINED", tmp_path / "trained")
    return tmp_path


class Scorer:
    def __init__(self, path):
        self.path, self.made_from = path, state.code_state()


def save_table(path, made_from):
    path.parent.mkdir(exist_ok=True)
    np.savez(path, question=np.zeros(3), made_from=made_from)


def test_an_old_table_of_signals_is_refused(cache, monkeypatch):
    path = trials.trials_file("hr", "en", False)
    monkeypatch.setattr(trials, "table_state", lambda name, system, language: f"{system} {language}")
    save_table(path, trials.trials_state("hr", "en", False))
    assert set(trials.load_trials("hr", "en", False)) == {"question", "made_from"}
    with monkeypatch.context() as other:
        other.setattr(trials, "table_state", lambda *_: "new translation")
        with pytest.raises(SystemExit, match="run experiments.trials again"):
            trials.load_trials("hr", "en", False)
    state.trained("box_scorer.json").write_text("another scorer")
    with pytest.raises(SystemExit, match="other signals or score tables"):
        trials.load_trials("hr", "en", False)


def test_each_question_gets_the_scorer_that_never_saw_it(cache, monkeypatch):
    # the parts of both systems differ; the wrong list would hand out scorers that saw the question
    monkeypatch.setattr(BoxScorer, "load", staticmethod(lambda path: Scorer(path)))
    for pictures, parts in ((False, [0, 1, 2]), (True, [2, 0, 1])):
        folder = boxes.scorer_files("hr", pictures)
        folder.mkdir(parents=True)
        np.save(folder / "parts.npy", np.arange(5)[:, None] == parts)
    for pictures, parts in ((False, [0, 1, 2]), (True, [2, 0, 1])):
        scorer_of = boxes.scorers_for("hr", pictures)
        folder = boxes.scorer_files("hr", pictures)
        assert [scorer_of(q).path for q in range(3)] == [folder / f"part_{k}.json" for k in parts]
        assert boxes.question_parts("hr", pictures)[0] == ({parts.index(0)}, {parts.index(0)})


def test_nobody_learns_from_a_question_with_pages_in_two_parts(cache):
    folder = boxes.scorer_files("hr", False)
    folder.mkdir(parents=True)
    touched = np.zeros((boxes.PARTS, 3), bool)
    touched[[0, 1, 1, 3], [0, 0, 1, 2]] = True                          # question 0 has pages in two parts
    np.save(folder / "parts.npy", touched)
    own, never = zip(*boxes.question_parts("hr", False))
    assert own[:4] == ({0}, {1}, set(), {2})                            # everybody is judged once
    assert never[:4] == ({0}, {0, 1}, set(), {2})


def test_the_parts_keep_families_and_questions_apart():
    def row(question, family):
        return boxes.Example(question, family, {}, [], (0, 0, 1, 1), {}, *(np.zeros(1),) * 3, {})
    rows = [row(q, f) for q, f in ((0, 0), (0, 1), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5))]
    for train, test, asked in boxes.folds(rows):
        assert not {rows[i].family for i in train} & {rows[i].family for i in test}
        assert not {rows[i].question for i in train} & asked
