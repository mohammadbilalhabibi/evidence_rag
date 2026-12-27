"""Scores of every question against every page for one search method.

    python -m experiments.scores hr --system colbert --languages en de

The result is one table (questions x pages) per language in the cache. All later experiments only read
these tables. The page vectors are kept too; an interrupted run continues where it stopped.
"""

import argparse
import time
from collections.abc import Callable

import numpy as np

from evidence_rag.bm25 import BM25
from evidence_rag.build import FULL, index_folder, open_images, passage_index, pause, text_index
from evidence_rag.data import Page, load_pages, load_questions
from evidence_rag.dense import SentenceModel, best_per_page
from evidence_rag.late import TextModel, TokenIndex
from evidence_rag.pages import layouts, page_text
from evidence_rag.settings import DATASETS
from evidence_rag.vision import PageReader

from .common import score_file, table_state
from .state import begin
from .translate import questions_in


def searcher(name: str, system: str, pages: list[Page],
             threads: int) -> Callable[[list[str]], np.ndarray]:
    """Function that scores questions against all pages of a domain.

    The names ending in _given use the page text of the data set instead of my own extraction. They
    are only needed to compare with published numbers.
    """
    if system in ("bm25", "bm25_given"):
        own = system == "bm25"
        index = BM25([page_text(p)[0] for p in layouts(name, pages)] if own else [p.text for p in pages])
        return lambda questions: np.stack([index.scores(q) for q in questions])
    if system == "e5":
        encoder, (vectors, page_of) = SentenceModel(threads=threads), passage_index(name, pages, threads)
        return lambda questions: best_per_page(encoder.encode(questions, "query") @ vectors.T,
                                               page_of, len(pages))
    if system.startswith("vision"):                                # built by evidence_rag.build --images
        edge = int(system.removeprefix("vision") or FULL)
        images, reader = open_images(name, pages, edge), PageReader(device="CPU")
        return lambda questions: images.scores([q.vectors for q in reader.read_questions(questions)])
    model = TextModel(threads=threads)
    if system == "colbert":
        tokens = text_index(name, pages, threads)
    else:                                                          # colbert_given, colbert512_given
        longest = int(system.removesuffix("_given").removeprefix("colbert") or 4096)
        tokens = TokenIndex.create(index_folder(name, system), [p.text for p in pages],
                                   lambda t: model.encode(t, "document", longest, batch=4), pause=pause)
    return lambda questions: tokens.scores([q.vectors for q in model.encode(questions, "query")])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=DATASETS)
    parser.add_argument("--system", nargs="+", required=True)
    parser.add_argument("--languages", nargs="+", default=["en", "de"])
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    begin(args.name)
    pages, questions = load_pages(args.name), load_questions(args.name)
    for system in args.system:
        start, search = time.time(), searcher(args.name, system, pages, args.threads)
        for language in args.languages:
            table = search(questions_in(args.name, language, questions)).astype(np.float32)
            path = score_file(args.name, system, language)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, table)
            path.with_suffix(".txt").write_text(table_state(args.name, system, language), encoding="utf-8")
        print(f"{system}: {len(questions)} questions x {len(pages)} pages, {time.time() - start:.0f} s",
              flush=True)


if __name__ == "__main__":
    main()
