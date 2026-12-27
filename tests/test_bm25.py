"""My BM25 against the reference library, and the explanation of a score."""

import bm25s
import numpy as np
import Stemmer

from evidence_rag.bm25 import BM25, words

TEXTS = ["The torque of the bolts is 45 Nm.", "Remove the bolts and the engine cover.",
         "Engine oil must be checked before every flight.", "Appendix"]


def test_words_are_stems_without_stopwords():
    assert words("The aircraft engines are not checked") == ["aircraft", "engin", "check"]


def test_same_scores_as_the_reference_library():
    stemmer = Stemmer.Stemmer("english")
    reference = bm25s.BM25()
    options = {"stopwords": "en", "stemmer": stemmer, "show_progress": False}
    reference.index(bm25s.tokenize(TEXTS, **options), show_progress=False)
    for question in ("engine bolts torque", "check the oil", "unknown word"):
        tokens = bm25s.tokenize(question, return_ids=False, **options)
        expected = reference.get_scores(tokens[0])
        assert np.allclose(BM25(TEXTS).scores(question), expected, atol=1e-5)


def test_question_without_known_words():
    assert not BM25(TEXTS).scores("xyzzy").any()


def test_rare_words_count_more():
    index = BM25(TEXTS)
    assert index.weight("torqu") > index.weight("bolt") and index.weight("zzz") > index.weight("torqu")


def test_hidden_texts_leave_no_trace_in_the_statistics():
    hidden = np.array([True, False, False, False])
    seen = BM25(TEXTS).without(hidden)
    fresh = BM25(TEXTS[1:])
    for question in ("engine bolts torque", "check the oil", "bolts bolts cover"):
        assert np.isneginf(seen.scores(question)[0])
        assert np.allclose(seen.scores(question)[1:], fresh.scores(question))
    assert seen.weight("torqu") == fresh.weight("torqu") > BM25(TEXTS).weight("torqu")


def test_unknown_words_are_noticed():
    index = BM25(TEXTS)
    assert index.known("torque of the bolts") == 1 and index.known("unemployment statistics") == 0
    assert 0 < index.known("torque statistics") < 0.5                       # the unknown word weighs more
    alone = [i for i, text in enumerate(TEXTS) if "torque" in text]
    assert index.without(np.isin(np.arange(len(TEXTS)), alone)).known("torque") == 0
