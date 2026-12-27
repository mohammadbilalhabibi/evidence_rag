"""The README is filled from result files."""

import json

import pytest

from experiments import report


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    (tmp_path / "hr_boxes.json").write_text(json.dumps({"pages": 1728, "gain": [0.117, 0.096, 0.138]}))
    return tmp_path


def test_numbers_come_from_the_files(results):
    text = ("On <!-- N:hr_boxes/pages|int -->old<!-- /N --> pages, "
            "<!-- N:hr_boxes/gain|signed -->?<!-- /N -->.")
    new = report.filled(text)
    assert "1,728<!-- /N --> pages" in new and "+0.12 (+0.10 to +0.14)" in new
    assert report.filled(new) == new                               # a second run changes nothing


def test_counts(results):
    (results / "details.json").write_text(json.dumps({"replies": [5, 25]}))
    assert report.number("details/replies|of") == "5 of 25"


def test_every_filled_text_exists():
    assert all(path.is_file() for path in report.TEXTS)


def test_the_open_check_is_named_until_a_person_has_read_the_answers(results):
    text = "a\n<!-- TABLE:review -->\nold\n<!-- END -->\nb"
    assert "Still open" in report.filled(text) and "old" not in report.filled(text)
    (results / "review.json").write_text(json.dumps({"answers read": 40, "answers from": "industrial",
                                                     "pages read": 40, "pages from": "hr",
                                                     "answers the question": [0.5, 0.35, 0.65]}))
    assert "answers the question: 50 (35 to 65) %" in report.filled(text)


def test_the_final_system_is_the_one_that_was_written_down(results):
    for tag, value in (("", 1), ("_pictures", 2)):
        (results / f"hr_boxes{tag}.json").write_text(json.dumps({"value": value}))
    assert report.final("hr", "boxes") == {"value": 1}
    (results / "frozen.json").write_text(json.dumps({"final system": "text and pictures"}))
    assert report.final("hr", "boxes") == {"value": 2}


def test_formats():
    assert report.percent(0.4321) == "43" and report.percent([0.4321, 0.4, 0.5], True) == "43 (40 to 50)"
    assert report.points([0.0283, -0.0001, 0.0601]) == "+2.8 (+0.0 to +6.0)"
    assert report.percent(None) == "–" and report.decimal([0.5, 0.4, 0.6]) == "0.50 (0.40 to 0.60)"
    assert report.rows(["a", "b"], [["1", "2"]]) == "| a | b |\n| --- | :-: |\n| 1 | 2 |"


def test_the_picture_table_shows_the_difference_with_its_interval(results):
    place = {"text": [0.33, 0.28, 0.38], "text and pictures": [0.35, 0.3, 0.4],
             "difference": [0.017, -0.011, 0.049]}
    for name in report.DOMAINS:
        (results / f"{name}_compare.json").write_text(json.dumps(
            {"right places": {"en": place, "de_en": place, "both": place}}))
    assert report.table_picture().count("| +1.7 (-1.1 to +4.9) |") == 6
