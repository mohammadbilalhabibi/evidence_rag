"""Numbers, units and citations: the checks that decide whether a sentence is shown as proven."""

import pytest

from evidence_rag.answer import EXAMPLE, NOT_FOUND, SHOWN, Sentence, messages, parse
from evidence_rag.check import Quantity, check, numbers_supported, quantities, value_of


@pytest.mark.parametrize("text, value", [
    ("1,234.5", 1234.5), ("1.234,5", 1234.5), ("1 234", 1234), ("12,500", 12500), ("2,5", 2.5),
    (".032", 0.032), ("-0.125", -0.125),
    ("0.125", 0.125), ("0,125", 0.125), ("3.14", 3.14), ("1,234,567", 1234567)])
def test_english_and_german_ways_to_write_a_number(text, value):
    assert value_of(text) == value


def test_numbers_are_read_with_their_units():
    found = quantities("Torque 45 Nm at 3,000 psi, 12.5 % more in 2022 (EUR 5 or 7 percentage points)")
    assert found == [Quantity(45, "newton metre"), Quantity(3000, "psi"), Quantity(12.5, "percent"),
                     Quantity(2022, None), Quantity(5, "euro"), Quantity(7, "points")]


def test_words_that_look_like_units_are_not_units():
    assert quantities("It rose by 5 in 2023 and is now a problem for 7 a year") == [
        Quantity(5, None), Quantity(2023, None), Quantity(7, None)]


def test_ranges_years_and_names():
    assert [q.value for q in quantities("10-60 Nm")] == [10, 60]
    assert [q.value for q in quantities("a change of -2.5 points")] == [-2.5]
    assert [q.value for q in quantities("In 2019 263 000 workers")] == [2019, 263000]
    assert quantities("bolt M8 of the T56") == []


@pytest.mark.parametrize("sentence, good", [
    ("The torque is 45 Nm.", True), ("Das Drehmoment beträgt 45 Nm.", True), ("The torque is 46 Nm.", False),
    ("The torque is 45 psi.", False), ("It is 12,5 Prozent.", True), ("The bolts must be tight.", True)])
def test_every_number_must_stand_in_the_evidence(sentence, good):
    assert numbers_supported(sentence, "Tighten the bolts to 45 Nm (12.5 % more than before).") is good


@pytest.mark.parametrize("sentence, evidence", [
    ("The torque is 50 inch-pounds.", "Torque bolts to 50 in. lbs."), ("50 inch-pounds", "50 in.-lbs."),
    ("90 foot-pounds", "90 ft. lbs."), ("Das Drehmoment ist 45 Zoll-Pfund.", "45 in-lb"),
    ("Das Drehmoment ist 45 Fuß-Pfund.", "45 foot-pounds"), ("The torque is 100.", "AN4 5 80 100 125"),
    ("EUR 1 482 766 824 were paid.", "Germany | 1 482 766 824\n146 | Labour"), ("1,25 Zoll", "1.250 inch"),
    ("alle 30 Flugstunden", "every 30 flight hours"), ("30 Betriebsstunden", "30 hours"),
    ("5 days", "5 calendar days"), ("It was 49 %.", "Austria 49 Belgium 51"), ("70 degrees", "70 °F"),
    ("49 Nm", "Bolt | Torque (Nm)\nM10 | 49"), ("von 25 auf 30 %", "from 25 % to 30 %"),
    ("70 °F", "70° F"), ("5 Milliarden Euro", "€5 billion"), ("5 million", "in million: 5 | 7"),
    ("every ten days", "every 10 days"), ("zwei Pumpen", "two pumps"), ("25 Länder", "25 countries"),
    ("im Alter von 30–34 Jahren", "EU movers aged 30–34 across Member States"),
    ("Die 15- bis 24-Jährigen", "people aged 15 to 24 years"), ("0.032 inch", ".032 inch safety wire"),
    ("Use 3 switches", "Press the 3 pushbuttons"), ("zwei Stufen", "a two stage pump"),
    ("The rate was 45 %.", "Share, % | 45\nA new row"), ("50 in-lb", "50 lb-in"),
    ("The temperature is -55 °C.", "-55°C (-67°F)"),
    ("in the EU27", "in the EU-27"), ("Use an AN6 bolt.", "Bolt | AN6 | 3")])
def test_the_same_quantity_in_another_form(sentence, evidence):
    assert numbers_supported(sentence, evidence)


@pytest.mark.parametrize("sentence, evidence", [
    ("Halten Sie 50 Meter Abstand.", "Keep a distance of 50 feet."), ("It is 30 bar.", "30 psi"),
    ("5 Wochen", "5 days"), ("5 Kilogramm", "5 pounds"), ("45 Newtonmeter", "45 in-lb"), ("5 kV", "5 V"),
    ("70 °C", "70° F"), ("The share was 25 %.", "In total 25 countries answered; the share was 30 %."),
    ("every ten days", "every 30 days"), ("The torque is 25 Nm.", "Keep it below 25 kPa."),
    ("Wait 30 minutes.", "Turn it by 30 degrees."), ("Use three bolts.", "Use four bolts."),
    ("5 million euros", "5 million dollars"), ("EUR 5 billion", "EUR 5"), ("5 billion", "5 million"),
    ("25 workers", "25 million workers"), ("50 inch-pounds", "50 foot-pounds"), ("50 inch", "50 in-lb"),
    ("The gap is .007 inch.", "a gap of .005 to .010 inch"), ("1250 inches", "1.25 inch"),
    ("Use an AN6 bolt.", "Use an AN4 bolt."), ("Use bolt M10.", "Use bolt M8.")])
def test_the_same_number_with_another_meaning(sentence, evidence):
    assert not numbers_supported(sentence, evidence)


def test_citations_are_found_before_and_behind_the_full_stop():
    answer = parse("The torque is 45 Nm [2]. It is checked twice. [1][3]", 3)
    assert answer.found and [(s.text, s.cites) for s in answer.sentences] == [
        ("The torque is 45 Nm.", [2]), ("It is checked twice.", [1, 3])]


def test_a_citation_that_does_not_exist_proves_nothing():
    answer = parse("It is 45 Nm [7].", 3)
    assert answer.sentences == [Sentence("It is 45 Nm.", [])]
    verdict = check(answer.sentences[0], ["a", "b", "c"])
    assert not verdict.cited and not verdict.numbers


@pytest.mark.parametrize("raw", ["NOT FOUND", "Not found.", "**NOT FOUND**", "",
                                 "<think>\n\n</think>\n\nNOT FOUND"])
def test_refusals_are_recognised(raw):
    assert not parse(raw, 3).found


@pytest.mark.parametrize("raw", [
    "The text does not explicitly state whether Estonia presented reforms, only a schedule. [1]",
    "No, the provided text does not contain information about Estonia presenting reforms.",
    "[1] The text does not contain information on the percentage of workers.",
    "Der Text enthält keine Angaben zum Drehmoment [1].", "Das Drehmoment wird im Text nicht genannt [2].",
    "There is no information about the inventor in the text [1].", "[1] NOT FOUND", "NOT_FOUND",
    "The text provides no information about it [1].", "Der Text enthält keine Antwort auf die Frage.",
    "Der Text nennt keinen Erfinder [1].", "It lists torques. Therefore, the answer is NOT FOUND.",
    "The provided text describes the filter, but it does not mention its price [1]."])
def test_refusals_in_a_whole_sentence_are_recognised(raw):
    assert not parse(raw, 3).found


@pytest.mark.parametrize("raw", [
    "The pump must not be run dry [1].", "The filter does not contain a gasket [1].",
    "Die Pumpe darf nicht trocken laufen [1].", "No, the valve is not included in the kit [2].",
    "If there is no indication on the gauge, replace the sensor [1].",
    "There is no indication of leakage after the test [1].", "The tank has no information plate [1].",
    "The housing has a seal, but it does not contain a gasket [1].",
    "It is not given to patients [1].", "The list of documents contains 12 entries [1]."])
def test_answers_with_a_not_are_answers(raw):
    assert parse(raw, 3).found


@pytest.mark.parametrize("raw, expected", [
    ("Die Quote lag am 31. Dezember 2023 bei 5 % [1].", ["Die Quote lag am 31. Dezember 2023 bei 5 %."]),
    ("The torque is approx. 25 Nm [1].", ["The torque is approx. 25 Nm."]),
    ("1. The filter is changed [1].\n2. The bolt is tight [2].",
     ["The filter is changed.", "The bolt is tight."]),
    ("The U.S. Air Force uses T.O. 00-25-172 [1]. It is old.",
     ["The U.S. Air Force uses T.O. 00-25-172.", "It is old."]),
    ("Siehe Nr. 5 und Abb. 3 [2]. Danach folgt z. B. Öl.",
     ["Siehe Nr. 5 und Abb. 3.", "Danach folgt z. B. Öl."]),
    ("No. The valve is shut [1].", ["No.", "The valve is shut."]),
    ("It is 25. The rest is 30 [1].", ["It is 25.", "The rest is 30."])])
def test_a_full_stop_does_not_always_end_a_sentence(raw, expected):
    assert [s.text for s in parse(raw, 3).sentences] == expected


def test_a_remark_about_missing_text_is_no_part_of_the_answer():
    answer = parse("The torque is 45 Nm [1]. The text does not mention the tool.", 3)
    assert answer.found and [s.text for s in answer.sentences] == ["The torque is 45 Nm."]


def test_pieces_are_numbered_from_one():
    text = messages("How much?", ["first piece", "second piece"])[-1]["content"]
    assert "[1] first piece" in text and "[2] second piece" in text and text.endswith("Question: How much?")


def test_the_examples_for_the_model_pass_the_own_checks():
    for language, shown in SHOWN.items():
        assert not parse(shown[1][1], 2).found
        for example, source in ((shown[0], 2), (shown[2], 1)):
            sentence = parse(example[1], 2).sentences[0]
            verdict = check(sentence, EXAMPLE)
            assert sentence.cites == [source] and verdict.cited and verdict.numbers, language


def test_the_way_out_can_be_left_out():
    for language in SHOWN:
        assert NOT_FOUND in str(messages("How?", ["a"], language))
        assert NOT_FOUND not in str(messages("How?", ["a"], language, may_refuse=False))
