"""The final test runs once, with the state that was written down before."""

import json
import sys
from types import ModuleType

import pytest

from experiments import common, freeze, state


@pytest.fixture
def results(tmp_path, monkeypatch):
    for module in (common, freeze, state):
        monkeypatch.setattr(module, "RESULTS", tmp_path)
    monkeypatch.setattr(state, "TRAINED", tmp_path / "trained")
    monkeypatch.setattr(state, "checksums", lambda: {"a.py": "1"})
    monkeypatch.delenv(state.AGAIN, raising=False)
    return tmp_path


def test_no_question_about_the_manuals_before_the_freeze(results):
    state.begin("hr")
    with pytest.raises(SystemExit, match="only for the final test"):
        state.begin("industrial")
    (results / "frozen.json").write_text(json.dumps({"files": {"a.py": "1"}}))
    state.begin("industrial")


def test_changed_code_stops_the_final_test(results, monkeypatch):
    (results / "frozen.json").write_text(json.dumps({"files": {"a.py": "0"}}))
    with pytest.raises(SystemExit, match="changed since the freeze"):
        state.begin("industrial")


def test_a_second_run_needs_a_reason_and_names_it(results, monkeypatch):
    (results / "frozen.json").write_text(json.dumps({"files": {"a.py": "0"}}))
    common.save("industrial", "boxes", {"f1": 1})
    with pytest.raises(SystemExit, match="runs once"):
        common.save("industrial", "boxes", {"f1": 2})
    monkeypatch.setenv(state.AGAIN, "new table")
    state.begin("industrial")
    common.save("industrial", "boxes", {"f1": 2})
    saved = common.read("industrial", "boxes")
    assert saved["f1"] == 2 and saved["repeated because"] == "new table"
    assert saved["changed since the freeze"] == ["a.py"]


def test_results_name_the_code_that_made_them(results, monkeypatch):
    common.save("hr", "boxes", {"f1": 1})
    used = common.read("hr", "boxes")["code"]
    assert "evidence_rag/metrics.py" in used and "evidence_rag/app.py" not in used
    assert freeze.outdated() == []
    monkeypatch.setattr(freeze, "checksum", lambda path: "other")
    assert "hr_boxes.json (evidence_rag/metrics.py)" in freeze.outdated()


def test_the_freeze_names_questions_labels_documents_and_models(tmp_path, monkeypatch):
    for file in ("hr/queries.parquet", "industrial/qrels.parquet", "industrial/pdfs/a.pdf",
                 "models/small/model.bin", "models/small/other.bin.part"):
        (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / file).write_bytes(file.encode())
    monkeypatch.setattr(freeze, "DATA", tmp_path)
    monkeypatch.setattr(freeze, "MODELS", tmp_path / "models")
    before = freeze.inputs()
    assert list(before) == ["hr/queries.parquet", "industrial/pdfs/a.pdf", "industrial/qrels.parquet",
                            "models/small/model.bin"]
    (tmp_path / "industrial/qrels.parquet").write_bytes(b"other labels")
    after = freeze.inputs()
    assert [k for k in before if before[k] != after[k]] == ["industrial/qrels.parquet"]


def test_a_module_with_an_invented_file_name_does_not_stop_a_result(monkeypatch):
    invented = ModuleType("invented")
    invented.__file__ = "_classes.py"                      # torch.classes looks like this
    monkeypatch.setitem(sys.modules, "invented", invented)
    monkeypatch.chdir(state.PROJECT)
    code = state.loaded_code()
    assert "_classes.py" not in code and "experiments/state.py" in code
