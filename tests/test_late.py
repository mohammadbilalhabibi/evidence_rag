"""Late interaction with a few short vectors; the model itself is not needed."""

import numpy as np

from evidence_rag.late import TokenIndex, Tokens, best_matches, lower


def unit(rows):
    rows = np.asarray(rows, np.float32)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def random_pages(sizes, seed=0):
    rng = np.random.default_rng(seed)
    return [Tokens(unit(rng.normal(size=(n, 8))) if n else np.zeros((0, 8), np.float32),
                   np.stack([np.arange(n), np.arange(n) + 1], axis=1)) for n in sizes]


def slow_score(question, page):
    return sum(max(float(q @ p) for p in page) for q in question) if len(page) else 0.0


def test_scores_equal_the_definition_and_empty_pages_score_zero():
    pages = random_pages([5, 0, 3, 9, 1, 0])
    questions = [unit(np.random.default_rng(i).normal(size=(n, 8))) for i, n in enumerate((4, 1, 6))]
    index = TokenIndex.build(pages)
    expected = [[slow_score(q, p.vectors) for p in pages] for q in questions]
    for block in (1, 7, 1000):                             # the block size must not change the result
        assert np.allclose(index.scores(questions, block), expected, atol=3e-3)


def test_create_continues_after_an_interruption(tmp_path):
    pages = random_pages([4, 6, 2, 5, 3])
    seen = []

    def encode(texts):
        if len(seen) == 2:
            raise KeyboardInterrupt
        seen.append(texts)
        return [pages[int(t)] for t in texts]

    texts = [str(i) for i in range(5)]
    try:
        TokenIndex.create(tmp_path, texts, encode, step=2)
    except KeyboardInterrupt:
        pass
    done = list(seen)
    seen.clear()
    index = TokenIndex.create(tmp_path, texts, encode, step=2)
    assert done == [["0", "1"], ["2", "3"]] and seen == [["4"]]       # only the missing part is computed
    whole = TokenIndex.build(pages)
    assert np.array_equal(index.vectors, whole.vectors) and np.array_equal(index.starts, whole.starts)
    assert np.array_equal(index.page(3)[1], pages[3].spans)


def test_best_matches_point_to_the_right_token():
    page = np.eye(8, dtype=np.float32)
    where, how_good = best_matches(page[[6, 2]], page)
    assert where.tolist() == [6, 2] and how_good.tolist() == [1.0, 1.0]


def test_lower_case_keeps_every_position():
    text = "\u0130stanbul ABC"                              # Python makes two characters of the first one
    assert len(text.lower()) == len(text) + 1
    assert len(lower(text)) == len(text) and lower(text).endswith("stanbul abc")
