"""The checks of the short answers against the labels of people."""

from evidence_rag.data import Label, Question
from evidence_rag.layout import PageLayout
from experiments import answers
from experiments.answers import checked, evaluate, key_of, marked_by_people

SHEET = PageLayout(612, 792, [])
# human boxes are stored in pixels at 200 dpi: this one is 72 to 144 points wide and high
HUMAN = Label(2, ["Text"], {1: [(200, 200, 400, 400)]})
QUESTION = Question(0, {"en": "How tight?"}, {}, [], "", [], "45 Nm", [], {71: HUMAN})


class Agrees:
    """Stands for the support model."""

    def support(self, evidence, sentence):
        return 0.9


def marked(page, box):
    return marked_by_people({1: HUMAN}.get(page), SHEET, box)


def test_a_source_counts_only_on_the_right_page_and_inside_the_human_box():
    assert marked(1, (72, 72, 144, 108)) == (True, True)
    assert marked(1, (72, 130, 144, 200)) == (True, False)
    assert marked(0, (72, 72, 144, 108)) == (False, False)


def test_an_answer_is_proven_by_one_good_sentence():
    row = {"question": 0, "raw": "It is 45 Nm [2]. It is 90 Nm [1].", "pieces": ["Clean it.", "Use 45 Nm."],
           "origin": [[0, [0, 0, 9, 9]], [1, [72, 72, 144, 108]]]}
    out = checked(row, Agrees(), marked)
    assert out["proven"] and [s["all"] for s in out["sentences"]] == [True, False]
    assert [s["human box"] for s in out["sentences"]] == [True, False]
    shares = evaluate([out])
    assert shares["numbers are in the source"][0] == 0.5
    assert shares["source is on a labelled page"][0] == 0.5


def test_a_refusal_proves_nothing():
    row = {"question": 0, "raw": "NOT FOUND", "pieces": ["a"], "origin": [[0, [0, 0, 1, 1]]]}
    out = checked(row, Agrees())
    assert not out["found"] and not out["proven"] and evaluate([out]) == {"questions": 1}


def test_an_old_answer_is_only_used_for_exactly_the_same_input(tmp_path, monkeypatch):
    asked = []

    class Model:
        def __init__(self, threads):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def ask(self, question, pieces, language, may_refuse):
            asked.append(pieces)
            return answers.parse("It is 45 Nm [1].", len(pieces))
    monkeypatch.setattr(answers, "Writer", Model)
    monkeypatch.setattr(answers, "CACHE", tmp_path)
    (tmp_path / "hr").mkdir()
    task = {"question": 0, "case": "complete", "pieces": ["Use 45 Nm."], "origin": []}
    for tasks in ([task], [task], [task | {"pieces": ["Use 50 Nm."]}], [task | {"pieces": []}]):
        rows = answers.write("hr", [QUESTION], "en", tasks, 1)
    assert asked == [["Use 45 Nm."], ["Use 50 Nm."]]
    assert not answers.parse(rows[0]["raw"], 0).found                    # no marked place: not found
    assert key_of("a", ["b"], "en", True) != key_of("a", ["b"], "en", False)
