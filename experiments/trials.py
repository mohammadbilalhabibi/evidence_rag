"""Runs the whole search for every question in three situations and writes down what it finds.

    python -m experiments.trials hr --language en

complete         all pages can be found
topic missing    the documents that answer the question are hidden
proof missing    only the pages that answer the question (and their neighbours) are hidden

For the ten best pages the table keeps all signals, whether people labelled the page, and how well the
box of the system fits the human boxes. experiments.outcomes learns and evaluates with this table.
"""

import argparse
import sys
import time
from collections.abc import Callable

import numpy as np

from evidence_rag.bm25 import BM25
from evidence_rag.boxes import BoxScorer
from evidence_rag.build import image_system
from evidence_rag.data import load_pages, load_questions
from evidence_rag.evidence import Finder
from evidence_rag.metrics import best_annotator, zone_f1
from evidence_rag.pages import human_boxes, page_text, stamp
from evidence_rag.search import examine, positions
from evidence_rag.settings import CACHE, DATASETS

from .common import EDGE, asked_questions, finder, table, table_state
from .hiding import LEVELS, families, hidden_pages
from .state import begin, signal_state

SITUATIONS = ("complete", *LEVELS)
SYSTEMS = ("bm25", "colbert", "e5")


def run(name: str, language: str, systems: tuple[str, ...], find: Finder,
        scorer_of: Callable[[int], BoxScorer]) -> dict[str, np.ndarray]:
    """One row per question, situation and candidate page."""
    pages, questions = load_pages(name), load_questions(name)
    asked = asked_questions(name, language, questions, pictures=find.pictures is not None)
    texts = [page_text(layout)[0] for layout in find.index.layouts]
    family, words, where = families(pages, texts), BM25(texts), positions(pages)
    scores = {s: table(name, image_system(EDGE) if s == "vision" else s, language)
              for s in systems if s != "bm25"}
    rows: list[dict[str, float]] = []
    for i, (q, a) in enumerate(zip(questions, asked)):
        for number, situation in enumerate(SITUATIONS):
            hidden = hidden_pages(situation, q, pages, family) if number else np.zeros(len(pages), bool)
            seen = words.without(hidden)
            raw = {"bm25": seen.scores(a.english)}
            raw |= {s: np.where(hidden, -np.inf, t[i]) for s, t in scores.items()}
            chosen, signals, found = examine(a, raw, seen, find, where, scorer_of(i))
            for k, page in enumerate(chosen):                      # no row if every page is hidden
                label = q.labels.get(pages[page].pid)
                f1 = 0.0
                if label and label.zones and found[k].marks:
                    zones = human_boxes(label, find.index.layouts[page])
                    f1 = best_annotator(zone_f1, [m.box for m in found[k].marks], zones)
                rows.append({"question": i, "situation": number, "place": k, "page": page,
                             "labelled": label is not None, "f1": f1}
                            | {n: v[k] for n, v in signals.items()})
    return {key: np.array([r[key] for r in rows]) for key in rows[0]}


def trials_file(name: str, language: str, pictures: bool):
    return CACHE / name / f"trials_{language}{'_pictures' if pictures else ''}.npz"


def trials_state(name: str, language: str, pictures: bool) -> str:
    """Checksum of the signals and of the score tables behind the trials."""
    systems = [*SYSTEMS, image_system(EDGE)] if pictures else SYSTEMS
    return stamp(signal_state(pictures), [table_state(name, s, language) for s in systems])


def load_trials(name: str, language: str, pictures: bool) -> dict[str, np.ndarray]:
    """The saved table. It is refused if the signals or the box scorer changed since it was made."""
    path = trials_file(name, language, pictures)
    columns = dict(np.load(path))
    if str(columns.get("made_from", "")) != trials_state(name, language, pictures):
        sys.exit(f"{path} was made with other signals or score tables; run experiments.trials again")
    return columns


def main() -> None:
    from .boxes import scorers_for
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=DATASETS)
    parser.add_argument("--language", default="en", choices=("en", "de", "de_en"))
    parser.add_argument("--pictures", action="store_true", help="also use the image model")
    args = parser.parse_args()
    begin(args.name)
    start = time.time()
    made_from = trials_state(args.name, args.language, args.pictures)      # before the run: files may change
    systems = (*SYSTEMS, "vision") if args.pictures else SYSTEMS
    out = run(args.name, args.language, systems, finder(args.name, args.pictures),
              scorers_for(args.name, args.pictures))
    np.savez_compressed(trials_file(args.name, args.language, args.pictures), **out,
                        made_from=made_from)
    print(f"{args.language}: {len(out['question'])} candidate pages, {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
