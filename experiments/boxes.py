"""Marking the evidence: how well do the boxes of the system match the boxes of people?

    python -m experiments.boxes hr

This is a partial result: the right page is given, only the place on it is searched. All numbers are
means over the pages of a question and then over the questions. On HR the scorer is trained and tested
on different documents (five parts, two editions of one report stay together); a question that touches
several documents is never used for training and testing at the same time. The final scorer is trained
on all of HR. A labelled page on which the program finds neither text nor a figure counts as 0.
"""

import argparse
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from evidence_rag.boxes import BoxScorer, choose, matrix, merge, widen
from evidence_rag.data import Box, load_pages, load_questions
from evidence_rag.evidence import Finder
from evidence_rag.metrics import areas, best_annotator, overlaps, zone_f1, zone_iou
from evidence_rag.pages import human_boxes, page_text
from evidence_rag.settings import CACHE, DATASETS, SEED
from evidence_rag.signals import Unit

from .common import KINDS, RIGHT, asked_questions, finder, has_kind, save, spread
from .hiding import families
from .state import begin, code_state, trained

PARTS = 5
BUDGETS = (0.1, 0.2, 0.3)                      # share of the page that may be marked
SINGLE = {"best unit by BM25": "bm25", "best unit by ColBERT": "late", "best unit by heat map": "image"}
MATCH = ("bm25", "cover", "late", "image", "asks")       # signals that depend on the question


@dataclass
class Example:
    """One labelled page of one question."""

    question: int
    family: int                               # editions of the same report stay together
    kinds: dict[str, bool]
    items: list[Unit]
    page: Box                                 # the whole page as a box
    zones: dict[int, list[Box]]               # what people marked, in points
    size: np.ndarray                          # area of every unit
    shared: np.ndarray                        # marked area: annotators x units
    marked: np.ndarray                        # whole marked area of every annotator
    signals: dict[str, np.ndarray]

    @property
    def target(self) -> np.ndarray:
        """Share of every unit that people marked, averaged over the annotators."""
        return np.clip((self.shared / np.maximum(self.size, 1e-9)).mean(axis=0), 0, 1)


def examples(name: str, language: str = "en", find: Finder | None = None,
             pictures: bool = False) -> list[Example]:
    """One entry per question and labelled page with human boxes."""
    pages, questions = load_pages(name), load_questions(name)
    find = find or finder(name, pictures)
    family = families(pages, [page_text(layout)[0] for layout in find.index.layouts])
    asked = asked_questions(name, language, questions, pictures)
    where = {p.pid: i for i, p in enumerate(pages)}
    out = []
    for q in questions:
        for pid, label in q.labels.items():
            page = where[pid]
            items, layout = find.index.units[page], find.index.layouts[page]
            if not label.zones:
                continue
            zones, boxes = human_boxes(label, layout), [u.box for u in items]
            out.append(Example(
                q.group, family[pages[page].doc], {k: has_kind(label, k) for k in KINDS}, items,
                (0.0, 0.0, layout.width, layout.height), zones,
                np.array([(x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in boxes]),
                np.array([overlaps(boxes, z) for z in zones.values()]),
                np.array([areas(z, [])[0] for z in zones.values()]),
                find.signals(asked[q.group], page) if items else {}))
    return out


def folds(rows: list[Example], parts: int = PARTS) -> list[tuple[list[int], list[int], set[int]]]:
    """Splits by family of documents: training rows, test rows and the questions of the test documents."""
    docs = sorted({r.family for r in rows})
    order = np.random.default_rng(SEED).permutation(len(docs))
    out = []
    for part in range(parts):
        held = {docs[i] for i in order[part::parts]}
        test = [i for i, r in enumerate(rows) if r.family in held]
        asked = {rows[i].question for i in test}
        train = [i for i, r in enumerate(rows) if r.family not in held and r.question not in asked]
        out.append((train, test, asked))
    return out


def fit(rows: list[Example], names: list[str], **settings) -> BoxScorer:
    """Every question counts the same, like in the results. Inside a page large units count more."""
    rows = [r for r in rows if r.items]
    pages = Counter(r.question for r in rows)
    scorer = BoxScorer.fit(np.concatenate([matrix(r.signals, names) for r in rows]),
                           np.concatenate([r.target for r in rows]),
                           np.concatenate([r.size / r.size.sum() / pages[r.question] for r in rows]),
                           names, **settings)
    scorer.made_from = code_state()
    return scorer


def load_scorer(path: Path) -> BoxScorer:
    """A trained scorer; refused if the signals are made in another way than in its training."""
    scorer = BoxScorer.load(path)
    if scorer.made_from != code_state():
        sys.exit(f"{path} was trained with another version of the signals; run experiments.boxes hr again")
    return scorer


def cross_validate(rows: list[Example], names: list[str]) -> tuple[list[np.ndarray], list[BoxScorer]]:
    """Expected marked shares of the units of every page from a scorer that never saw its document."""
    share, scorers = [np.zeros(0)] * len(rows), []
    for train, test, _ in folds(rows):
        scorers.append(fit([rows[i] for i in train], names))
        for i in test:
            share[i] = shares_of(scorers[-1], rows[i])
    return share, scorers


def shares_of(scorer: BoxScorer, row: Example) -> np.ndarray:
    """Expected marked share of every unit; nothing for a page without text and figures."""
    return scorer.shares(matrix(row.signals, scorer.names)) if row.items else np.zeros(0)


def kept(row: Example, score: np.ndarray, budget: float) -> float:
    """Share of the human evidence inside the best units if only `budget` of the page may be marked."""
    room, got = budget * row.page[2] * row.page[3], np.zeros(len(row.shared))
    for i in np.argsort(-score, kind="stable"):
        if room <= 0:
            break
        part = min(1.0, room / max(row.size[i], 1e-9))
        got += part * row.shared[:, i]
        room -= row.size[i]
    return float((got / row.marked).mean())


def scorer_files(name: str, pictures: bool) -> Path:
    return CACHE / name / f"scorers{'_pictures' if pictures else ''}"


def question_parts(name: str, pictures: bool) -> list[tuple[set[int], set[int]]]:
    """For each part of the cross-validation: the questions to judge, and those not to learn from.

    A few questions have pages in documents of two parts. They are judged in the first one, but nobody
    may learn from them in either.
    """
    touched = np.load(scorer_files(name, pictures) / "parts.npy")                  # parts x questions
    first = np.where(touched.any(0), touched.argmax(0), -1)
    return [(set(np.flatnonzero(first == k).tolist()), set(np.flatnonzero(touched[k]).tolist()))
            for k in range(PARTS)]


def scorers_for(name: str, pictures: bool = False) -> Callable[[int], BoxScorer]:
    """Which scorer may look at a question: on HR one that never saw it, elsewhere the final one."""
    if name != "hr":
        final = load_scorer(trained(f"box_scorer{'_pictures' if pictures else ''}.json"))
        return lambda question: final
    folder = scorer_files(name, pictures)
    scorers = [load_scorer(folder / f"part_{k}.json") for k in range(PARTS)]
    first = np.load(folder / "parts.npy").argmax(0)     # made together with the scorers
    return lambda question: scorers[first[question]]


def people(rows: list[Example]) -> dict:
    """How well one person agrees with another one, on the pages that two people marked."""
    pairs = [(r.question, zone_f1(*list(r.zones.values())[:2]), zone_iou(*list(r.zones.values())[:2]))
             for r in rows if len(r.zones) > 1]
    if not pairs:
        return {"pages": 0, "questions": 0}
    group = [p[0] for p in pairs]
    return {"pages": len(pairs), "questions": len(set(group)), "f1": spread([p[1] for p in pairs], group),
            "iou": spread([p[2] for p in pairs], group),
            f"share of pairs with F1 of at least {RIGHT}": round(
                float(np.mean([p[1] >= RIGHT for p in pairs])), 4)}


def score(rows: list[Example], found: list[list[Box]]) -> dict:
    """F1 and IoU of one method: per question, per labelled page, by kind of evidence."""
    group = [r.question for r in rows]
    f1 = np.array([best_annotator(zone_f1, b, r.zones) for b, r in zip(found, rows)])
    out = {"f1": spread(f1, group), "f1 per labelled page": round(float(f1.mean()), 4),
           "iou": spread([best_annotator(zone_iou, b, r.zones) for b, r in zip(found, rows)], group),
           "f1 by kind": {}}
    for kind in KINDS:
        some = [i for i, r in enumerate(rows) if r.kinds[kind]]
        if some:
            out["f1 by kind"][kind] = spread(f1[some], [group[i] for i in some])
    two = [i for i, r in enumerate(rows) if len(r.zones) > 1]
    if two:                                    # against one person at a time, like a second person
        one = [np.mean([zone_f1(found[i], z) for z in rows[i].zones.values()]) for i in two]
        out["f1 on pages marked by two people"] = spread(one, [group[i] for i in two])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=DATASETS)
    parser.add_argument("--pictures", action="store_true", help="also use the heat map of the image model")
    args = parser.parse_args()
    begin(args.name)
    start, tag = time.time(), "_pictures" if args.pictures else ""
    rows = examples(args.name, pictures=args.pictures)
    names = list(next(r for r in rows if r.items).signals)
    blind = [n for n in names if not n.startswith(MATCH)]          # layout only, without the question
    print(f"{len(rows)} pages, {time.time() - start:.0f} s", flush=True)
    if args.name == "hr":
        share, scorers = cross_validate(rows, names)
        folder = scorer_files(args.name, args.pictures)
        folder.mkdir(parents=True, exist_ok=True)
        touched = np.zeros((PARTS, 1 + max(r.question for r in rows)), bool)
        for k, (scorer, (_, _, asked)) in enumerate(zip(scorers, folds(rows))):
            scorer.save(folder / f"part_{k}.json")
            touched[k, list(asked)] = True
        np.save(folder / "parts.npy", touched)
        shared = int((touched.sum(0) > 1).sum())
        unseen, _ = cross_validate(rows, blind)
        fit(rows, names).save(trained(f"box_scorer{tag}.json"))
        fit(rows, blind).save(trained("box_scorer_blind.json"))
    else:
        shared = 0
        final, without = (load_scorer(trained(f"box_scorer{kind}.json")) for kind in (tag, "_blind"))
        share = [shares_of(final, r) for r in rows]
        unseen = [shares_of(without, r) for r in rows]

    def marked(shares: list[np.ndarray]) -> list[list[Box]]:
        return [[m.box for m in merge(r.items, choose(s, r.size), r.page)] if r.items else []
                for r, s in zip(rows, shares)]

    def best(signal: str) -> list[list[Box]]:
        return [[widen(r.items[int(np.argmax(r.signals[signal]))].box, r.page)] if r.items else []
                for r in rows]
    boxes = {"whole page": [[r.page] for r in rows],
             "all text and figures": [[widen(u.box, r.page) for u in r.items] for r in rows]}
    orders = {"reading order": [-np.arange(len(r.items), dtype=float) for r in rows]}
    for label, signal in SINGLE.items():
        if signal in names:
            orders[label.replace("best unit by", "order of")] = [r.signals.get(signal, np.zeros(0))
                                                                 for r in rows]
            boxes[label] = best(signal)
    boxes |= {"scorer without the question": marked(unseen), "trained scorer": marked(share)}
    orders["order of the trained scorer"] = share
    group = [r.question for r in rows]
    labels = [label for q in load_questions(args.name) for label in q.labels.values()]
    result: dict = {"pages": len(rows), "questions": len(set(group)),
                    "labelled pages without a human box, left out": sum(not x.zones for x in labels),
                    "pages without any unit, counted as 0": sum(not r.items for r in rows),
                    "questions with pages in two parts of the cross-validation": shared,
                    "two people": people(rows),
                    "methods": {label: score(rows, found) for label, found in boxes.items()}}
    print({k: v for k, v in result.items() if k != "methods"})
    for label, entry in result["methods"].items():
        print(f"{label:28s} F1 {entry['f1']}  per page {entry['f1 per labelled page']}",
              f"IoU {entry['iou'][0]}", {k: v[0] for k, v in entry["f1 by kind"].items()},
              entry.get("f1 on pages marked by two people", [None])[0])
    base = [best_annotator(zone_f1, b, r.zones) for b, r in zip(boxes["scorer without the question"], rows)]
    full = [best_annotator(zone_f1, b, r.zones) for b, r in zip(boxes["trained scorer"], rows)]
    result["gain from the question"] = spread(np.subtract(full, base), group)
    print("gain from the question", result["gain from the question"])
    result["evidence kept"] = {
        label: {f"{b:.0%} of the page": spread([kept(r, s, b) for r, s in zip(rows, values)], group)
                for b in BUDGETS} for label, values in orders.items()}
    for label, entry in result["evidence kept"].items():
        print(f"{label:28s} kept", {k: v[0] for k, v in entry.items()})
    save(args.name, f"boxes{tag}", result)


if __name__ == "__main__":
    main()
