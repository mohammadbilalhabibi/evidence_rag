"""Lets the language model answer from the marked places and checks every sentence automatically.

    python -m experiments.answers hr --language en --questions 100

complete         the places that the whole system finds
topic missing    the same, but the documents with the answer are hidden
proof missing    the same, but only the labelled pages and their neighbours are hidden
right page       the marked places on a labelled page, no matter what the search found

In the two cases with hidden pages "NOT FOUND" would be right. This shows if a small model refuses on
its own when it is told to. No paid judge is used. The checks only compare an answer with the marked
text, and the network that judges the support makes mistakes (see experiments.support). They do not
show that an answer is right.
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from evidence_rag.answer import NOT_FOUND, Writer, messages, parse
from evidence_rag.assistant import PIECES, SUPPORT
from evidence_rag.bm25 import BM25
from evidence_rag.build import pause
from evidence_rag.check import SupportModel, check, numbers_supported
from evidence_rag.data import Box, Label, Question, load_pages, load_questions
from evidence_rag.layout import PageLayout
from evidence_rag.metrics import areas
from evidence_rag.pages import human_boxes, layouts, page_text, stamp
from evidence_rag.settings import CACHE, DATASETS, MODEL_FILES, SEED

from .common import asked_questions, finder, save, spread
from .hiding import families, hidden_pages
from .state import begin

ANSWERED = 100                                 # questions, drawn at random
CASES = ("complete", "topic missing", "proof missing", "right page")


def written_file(name: str) -> Path:
    """Every answer of the language model with a checksum of everything that it was given."""
    return CACHE / name / "written.jsonl"


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()] if path.exists() else []


def key_of(question: str, pieces: list[str], language: str, may_refuse: bool) -> str:
    """The same key means: the same model got the same text. So no old answer can be used by mistake."""
    return stamp(MODEL_FILES["answer"].files, messages(question, pieces, language, may_refuse=may_refuse))


def places(name: str, language: str, pictures: bool, some: list[int], cases: list[str]) -> list[dict]:
    """Which marked places the model reads for every question and case."""
    from .boxes import scorers_for
    from .outcomes import judged_pages
    pages, questions = load_pages(name), load_questions(name)
    asked = asked_questions(name, language, questions, pictures)
    find, scorer_of = finder(name, pictures), scorers_for(name, pictures)
    texts = [page_text(layout)[0] for layout in find.index.layouts]
    words, family = BM25(texts), families(pages, texts)
    where = {p.pid: i for i, p in enumerate(pages)}
    judged, limit = judged_pages(name, language, pictures)
    out = []
    for i in some:
        q = questions[i]
        for case in cases:
            if case == "right page":                               # the labelled page with the highest label
                best = [(where[max(q.labels, key=lambda pid: q.labels[pid].relevance)], 1.0)]
            else:
                best = judged[case][i]
            if not best:                                           # every page is hidden
                out.append({"question": i, "case": case, "answers": False, "chance": 0.0, "pieces": [],
                            "origin": []})
                continue
            seen = words
            if case in ("topic missing", "proof missing"):
                seen = words.without(hidden_pages(case, q, pages, family))
            pieces, origin = [], []
            for k, (page, chance) in enumerate(best):
                if k and chance < limit:
                    break
                for mark in find.look(asked[i], page, scorer_of(i), seen).marks:
                    pieces.append(find.text(page, mark))
                    origin.append([page, [round(v, 1) for v in mark.box]])
            out.append({"question": i, "case": case, "answers": bool(best[0][1] >= limit),
                        "chance": round(best[0][1], 4), "pieces": pieces[:PIECES],
                        "origin": origin[:PIECES]})
    return out


def write(name: str, questions: list[Question], language: str, tasks: list[dict], threads: int,
          may_refuse: bool = True) -> list[dict]:
    """Adds the raw answer to every task. Finished answers are kept, so an interrupted run continues."""
    known = {row["key"]: row["raw"] for row in lines(written_file(name))}
    keys = [key_of(questions[t["question"]].text[language[:2]], t["pieces"], language[:2], may_refuse)
            for t in tasks]
    left = {k: t for k, t in zip(keys, tasks) if k not in known and t["pieces"]}
    if left:
        with Writer(threads=threads) as writer, written_file(name).open("a", encoding="utf-8") as file:
            for key, task in left.items():
                pause()
                question = questions[task["question"]].text[language[:2]]
                known[key] = writer.ask(question, task["pieces"], language[:2], may_refuse=may_refuse).raw
                file.write(json.dumps({"key": key, "raw": known[key]}, ensure_ascii=False) + "\n")
                file.flush()
    # without any marked place there is nothing to read
    return [t | {"raw": known[k] if t["pieces"] else NOT_FOUND} for k, t in zip(keys, tasks)]


def marked_by_people(label: Label | None, page: PageLayout, box: Box) -> tuple[bool, bool]:
    """Is the cited place on a labelled page, and is at least half of it inside the boxes of one person?"""
    if label is None or not label.zones:
        return label is not None, False
    shares = [areas([box], zone) for zone in human_boxes(label, page).values()]
    return True, any(own and both / own >= 0.5 for own, _, both in shares)


def checked(row: dict, support: SupportModel,
            marked: Callable[[int, Box], tuple[bool, bool]] | None = None) -> dict:
    """The answer cut into sentences, each with its checks. `marked` tells what people say about a place."""
    answer, sentences = parse(row["raw"], len(row["pieces"])), []
    for sentence in answer.sentences:
        verdict = check(sentence, row["pieces"], support)
        agrees = verdict.cited and (verdict.support or 0.0) >= SUPPORT
        sentences.append({"text": sentence.text, "cites": sentence.cites, "cited": verdict.cited,
                          "numbers": verdict.cited and verdict.numbers, "agrees": agrees,
                          "support": round(verdict.support or 0.0, 4),
                          "all": agrees and verdict.numbers,
                          "somewhere": numbers_supported(sentence.text, "\n".join(row["pieces"]))})
        if marked:
            people = [marked(*row["origin"][c - 1]) for c in sentence.cites]
            sentences[-1] |= {"labelled page": any(p for p, _ in people),
                              "human box": any(b for _, b in people)}
    return row | {"found": answer.found, "sentences": sentences,
                  "proven": any(s["all"] for s in sentences)}


def evaluate(rows: list[dict]) -> dict:
    """Shares over the sentences of an answer, then means over the questions."""
    out: dict = {"questions": len(rows)}
    some = [r for r in rows if r["sentences"]]
    if some:
        out |= {"answers": len(some),
                "sentences per answer": round(float(np.mean([len(r["sentences"]) for r in some])), 2)}
        for label, key in (("names its source", "cited"), ("numbers are in the source", "numbers"),
                           ("support model agrees", "agrees"), ("all checks", "all"),
                           ("numbers are in any of the given places", "somewhere"),
                           ("source is on a labelled page", "labelled page"),
                           ("source is inside a human box", "human box")):
            out[label] = spread([float(np.mean([s[key] for s in r["sentences"]])) for r in some])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=DATASETS)
    parser.add_argument("--language", default="en", choices=("en", "de_en"))
    parser.add_argument("--pictures", action="store_true", help="places found with the image model")
    parser.add_argument("--questions", type=int, default=ANSWERED, help="drawn at random (seed 0)")
    parser.add_argument("--cases", nargs="+", default=list(CASES), choices=CASES)
    parser.add_argument("--always", action="store_true", help="the model is not told that it may refuse")
    parser.add_argument("--only-write", action="store_true", help="the checks follow in a second run")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    begin(args.name)
    pages, questions = load_pages(args.name), load_questions(args.name)
    some = np.random.default_rng(SEED).permutation(len(questions))[:args.questions].tolist()
    tasks = places(args.name, args.language, args.pictures, some, args.cases)
    rows = write(args.name, questions, args.language, tasks, args.threads, not args.always)
    if args.only_write:
        return
    support = SupportModel(threads=args.threads)
    shapes = layouts(args.name, pages)

    def marked(question: Question) -> Callable[[int, Box], tuple[bool, bool]]:
        return lambda page, box: marked_by_people(question.labels.get(pages[page].pid), shapes[page], box)
    rows = [checked(r, support, marked(questions[r["question"]])) for r in rows]
    result: dict = {"questions": len(some), "the model says not found": {}, "the judge says not found": {},
                    "questions with a proven sentence": {}, "checks": {}}
    for case in args.cases:
        of_case = [r for r in rows if r["case"] == case]
        result["the model says not found"][case] = spread([not r["found"] for r in of_case])
        result["the judge says not found"][case] = spread([not r["answers"] for r in of_case])
        # the system itself only answers above its limit
        shown = [r for r in of_case if r["answers"]]
        result["questions with a proven sentence"][case] = spread(
            [r["answers"] and r["proven"] for r in of_case])
        result["checks"][case] = evaluate(shown)
        print(case, result["the model says not found"][case], result["checks"][case])
    save(args.name, f"answers_{args.language}{'_always' * args.always}{'_pictures' * args.pictures}", result)


if __name__ == "__main__":
    main()
