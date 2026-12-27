"""Hiding the proof: whole documents, or only the marked pages."""

from evidence_rag.data import Label, Page, Question
from experiments.hiding import families, hidden_pages, title
from experiments.report import MISSED, relative_visible


def test_titles_without_code_year_and_part():
    assert title("employment_in_europe_2024-KEBD24002ENN") == title("employment_in_europe-KE0125067ENN")
    assert title("TO_00-25-172CL-3") == "TO_00-25-172" == title("TO_00-25-172")
    assert title("TO_00-25-245_1") == "TO_00-25-245"
    assert title("TO_1-1-3") != title("TO_1-1-8")


def test_known_gap_a_checklist_with_another_file_name_is_not_recognised():
    """Found after the final test: AFD-091005-056 is the checklist TO 00-25-172CL-2.

    The code is frozen, so the gap stays and the README names it. This test describes the gap; it has to be
    turned round when the relatives are found in another way.
    """
    assert title(MISSED) != title("TO_00-25-172") == title("TO_00-25-172CL-1")
    pages = [Page(0, "TO_00-25-172", 0, "the manual"), Page(1, "TO_00-25-172CL-1", 0, "a checklist"),
             Page(2, MISSED, 0, "another checklist")]
    family = families(pages, [p.text for p in pages])
    assert hidden_pages("topic missing", question(0), pages, family).tolist() == [True, True, False]


def test_a_relative_stays_visible_only_if_the_answer_is_on_one_side():
    assert relative_visible(["TO_00-25-172"]) and relative_visible(["TO_1-1-3", "TO_00-25-172CL-3"])
    assert relative_visible([MISSED]) and relative_visible([MISSED, "TO_1-1-3"])
    assert not relative_visible([MISSED, "TO_00-25-172"])          # with labels in both, both are hidden
    assert not relative_visible(["TO_1-1-3"]) and not relative_visible([])


def collection():
    shared = " ".join(f"step{i}" for i in range(40))
    texts = {("manual", 0): shared + " more about the pump", ("manual", 1): "the hose is long",
             ("manual", 2): "the valve", ("manual", 3): "the end", ("short guide", 0): shared,
             ("other", 0): "nothing in common with the first text"}
    return [Page(i, doc, number, text) for i, ((doc, number), text) in enumerate(texts.items())]


def question(*pages):
    return Question(0, {}, {}, [], "", [], "", [], {pid: Label(2, ["Text"]) for pid in pages})


def test_topic_missing_hides_the_document_and_the_document_that_repeats_it():
    pages = collection()
    family = families(pages, [p.text for p in pages])
    assert family["manual"] == family["short guide"] != family["other"]
    assert hidden_pages("topic missing", question(3), pages, family).tolist() == [True] * 5 + [False]
    assert hidden_pages("topic missing", question(5), pages, family).tolist() == [False] * 5 + [True]


def test_standard_text_does_not_join_documents():
    safety = "warning failure to follow this procedure may cause injury or death to personnel " * 2
    own = [" ".join(f"word{doc}{i}" for i in range(12)) for doc in range(5)]
    pages = [Page(i, name, 0, safety + text) for i, (name, text) in enumerate(zip("abcde", own))]
    assert len(set(families(pages, [p.text for p in pages]).values())) == 5
    assert len(set(families(pages[:2], [p.text for p in pages[:2]]).values())) == 1       # only two share it


def test_proof_missing_hides_only_the_page_and_its_neighbours_in_the_same_document():
    pages = collection()
    assert hidden_pages("proof missing", question(3), pages, {}).tolist() == [False, False, True, True,
                                                                              False, False]
    assert hidden_pages("proof missing", question(5), pages, {}).tolist() == [False] * 5 + [True]
