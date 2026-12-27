"""The answers of a person are counted as they are, and open questions do not count as "no"."""

import json
from types import SimpleNamespace

import pytest

from experiments import review


@pytest.fixture
def counted(tmp_path, monkeypatch):
    monkeypatch.setattr(review, "KEY", tmp_path / "key.json")
    monkeypatch.setattr(review, "RESULTS", tmp_path)
    key = {f"a{i}": {"all": i < 2} for i in range(4)}
    review.KEY.write_text(json.dumps({"build": "1", "answers": "industrial", "pages": "hr", "key": key}))

    def count(said):
        (tmp_path / "said.json").write_text(json.dumps(said))
        review.count(SimpleNamespace(file=tmp_path / "said.json"))
        return json.loads((tmp_path / "review.json").read_text())
    return count


def test_only_answered_questions_are_counted(counted):
    out = counted({"build": "1", "a0": {"supported": "yes", "answers": "yes"}, "a1": {"supported": "no"},
                   "a2": {"supported": "yes", "answers": "partly"},
                   "a3": {"supported": "unsure", "answers": "no"},
                   "p0": {"contains": "partly"}, "p1": {}})
    assert out["answers read"] == 4 and out["cannot tell"] == 1 and out["pages read"] == 1
    assert out["answers the question"][0] == pytest.approx(1 / 3, abs=1e-3)      # a1 is open: one of three
    assert out["answers the question at least partly"][0] == pytest.approx(2 / 3, abs=1e-3)
    assert out["everything in the answer is in the marked places"][0] == pytest.approx(2 / 3, abs=1e-3)
    assert out["checks passed, but the person disagrees"] == 1     # a1
    assert out["checks failed, but the person is satisfied"] == 1  # a2
    assert out["remaining page contains the answer"][0] == 0


def test_a_file_of_another_page_is_refused(counted):
    with pytest.raises(SystemExit, match="another version"):
        counted({"build": "2"})
