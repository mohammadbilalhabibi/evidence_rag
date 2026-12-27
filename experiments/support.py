"""How often is the support model wrong? It is the last check of every answer, so its own errors matter.

    python -m experiments.support hr

The reference answers of the data set are the test. Each one is checked twice:

right source    all text that people marked for the question; the model should agree
wrong source    the best place on a page that nobody marked for this question; the model should not agree

The network reads at most 512 word pieces. So a long source is read in parts of up to 1,000 letters, as
long as the pieces in real use, and the best agreement counts. The right source has more parts, so the
network gets more chances there: its real share of recognized right sources is rather lower.

Both labels are only nearly right: a reference answer often has several sentences and can need more than
the marked text (a drawing for example), and an unmarked page can contain the answer as well.

Before that, 30 short invented pairs with a clear answer show if the network works at all
(simple_pairs.json, some with an English source and a German sentence). The pass mark was written down
before the first run.
"""

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from evidence_rag.answer import sentences_of
from evidence_rag.assistant import SUPPORT
from evidence_rag.build import pause
from evidence_rag.check import SupportModel, numbers_supported
from evidence_rag.data import Box, load_pages, load_questions
from evidence_rag.dense import cut_text
from evidence_rag.layout import PageLayout
from evidence_rag.metrics import auroc
from evidence_rag.pages import human_boxes, stamp
from evidence_rag.settings import CACHE, MODEL_FILES
from evidence_rag.signals import units

from .answers import lines, places
from .common import finder, has_kind, save, spread
from .state import PACKAGE, begin

PAIRS = Path(__file__).with_name("simple_pairs.json")
PASS = 9, 2                                    # at least 9 of the 10 that follow, at most 2 of the 20 others


def text_inside(page: PageLayout, boxes: Sequence[Box]) -> str:
    """Every table row and paragraph that people marked: its middle or the middle of a line lies in a box."""
    def marked(box: Box) -> bool:
        x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        return any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in boxes)
    return "\n".join(u.text for u in units(page) if u.text.strip() and any(
        marked(b) for b in ([u.box] if u.kind == "row" else [u.box, *page.blocks[u.block].lines])))


def agreement(chance: Callable[[str, str], float], source: str, claim: str) -> float:
    """How far the network agrees with a claim: the best value over the parts of the source."""
    return max((chance(part, claim) for part in cut_text(source)), default=0.0)


def remembered(path: Path, chance: Callable[[str, str], float]) -> Callable[[str, str], float]:
    """The same function, but every value is saved, so that an interrupted run continues.

    The key holds the code and the model. So no old value can be used by mistake.
    """
    known = {row["key"]: row["chance"] for row in lines(path)}
    code = (PACKAGE / "check.py").read_text(encoding="utf-8")

    def ask(source: str, claim: str) -> float:
        key = stamp(code, MODEL_FILES["support"], source, claim)
        if key not in known:
            pause()
            known[key] = chance(source, claim)
            with path.open("a", encoding="utf-8") as file:
                file.write(json.dumps({"key": key, "chance": known[key]}) + "\n")
        return known[key]
    return ask


def simple_pairs(chance: Callable[[str, str], float]) -> dict:
    """How many of the invented sentences are accepted, and whether that reaches the pass mark."""
    rows = [(p["follows"], chance(p["evidence"], p["sentence"]) >= SUPPORT)
            for p in json.loads(PAIRS.read_text(encoding="utf-8"))]
    good, bad = [a for follows, a in rows if follows], [a for follows, a in rows if not follows]
    return {"follow": len(good), "follow, accepted": sum(good), "do not follow": len(bad),
            "do not follow, accepted": sum(bad), "passed": sum(good) >= PASS[0] and sum(bad) <= PASS[1]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=["hr"])
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    begin(args.name)
    questions, pages, find = load_questions(args.name), load_pages(args.name), finder(args.name)
    where, model = {p.pid: i for i, p in enumerate(pages)}, SupportModel(threads=args.threads)
    chance = remembered(CACHE / args.name / "support.jsonl", model.support)
    wrong = {t["question"]: t["pieces"] for t in places(args.name, "en", False, list(range(len(questions))),
                                                        ["proof missing"])}
    rows, empty = [], 0
    for q in questions:
        marked = {pid: x for pid, x in q.labels.items() if x.zones and has_kind(x, "text only")}
        claims = sentences_of(q.answer)
        if len(marked) != len(q.labels) or not claims or not wrong[q.group]:
            continue                                       # tables and pictures say more than their text
        layouts = {pid: find.index.layouts[where[pid]] for pid in marked}
        texts = [text_inside(layouts[pid], [box for zone in human_boxes(label, layouts[pid]).values()
                                            for box in zone]) for pid, label in marked.items()]
        right, other = "\n".join(t for t in texts if t), wrong[q.group][0]
        if not right:
            empty += 1
            continue
        for claim in claims:
            rows.append((q.group, *(agreement(chance, source, claim) for source in (right, other)),
                         numbers_supported(claim, right), numbers_supported(claim, other),
                         len(cut_text(right)), len(cut_text(other))))
    group, good, bad, same, other, long, short = (np.array(c) for c in zip(*rows))
    result = {"simple pairs": simple_pairs(chance),
              "questions": len(set(group.tolist())), "sentences": len(rows),
              "questions without text in the human boxes, left out": empty,
              "parts per source, right source": round(float(long.mean()), 1),
              "parts per source, wrong source": round(float(short.mean()), 1),
              "support model agrees, right source": spread(good >= SUPPORT, group),
              "support model agrees, wrong source": spread(bad >= SUPPORT, group),
              "numbers are in the source, right source": spread(same, group),
              "numbers are in the source, wrong source": spread(other, group),
              "both checks, right source": spread((good >= SUPPORT) & same, group),
              "both checks, wrong source": spread((bad >= SUPPORT) & other, group),
              "AUROC of the support model": round(float(auroc(good, bad)), 4)}
    for key, value in result.items():
        print(f"{key:44s} {value}")
    save(args.name, "support", result)


if __name__ == "__main__":
    main()
