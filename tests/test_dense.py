"""Passages for the vector search."""

from evidence_rag.dense import cut_text, passages


def test_a_long_table_is_cut_between_its_rows():
    table = "\n".join(f"Bolt {i} | {i} Nm" for i in range(200))
    parts = passages(["A title", table, "The end."])
    assert all(len(p) <= 1000 for p in parts) and "\n".join(parts) == f"A title\n{table}\nThe end."


def test_a_long_paragraph_is_cut_between_two_words():
    text = "word " * 500 + "end"
    parts = cut_text(text)
    assert " ".join(parts) == text and all(900 < len(p) <= 1000 for p in parts[:-1])
    assert "".join(cut_text("x" * 2500)) == "x" * 2500                      # nothing to cut at


def test_short_blocks_are_still_joined():
    assert passages(["a" * 400, "b" * 400, "c" * 400]) == ["a" * 400 + "\n" + "b" * 400, "c" * 400]
    assert passages([]) == [] and cut_text("  \n ") == ["  \n "]
