"""Builds the prepared examples: the page of the demo with real results, without models or server.

    python -m experiments.prepared industrial

The program draws the questions at random (seed 0) and fills five groups with a fixed size, so that
nobody picks the nice ones and every kind of mistake is there. The page says how often each case really
happens. Afterwards docs/examples/index.html can be opened with a double click.
"""

import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import numpy as np

from evidence_rag.answer import Writer
from evidence_rag.app import MAY_REFUSE, TITLES, WEB
from evidence_rag.assistant import Assistant, Place
from evidence_rag.check import SupportModel
from evidence_rag.data import Box, Label, Question, load_pages, load_questions
from evidence_rag.layout import PageLayout
from evidence_rag.metrics import best_annotator, zone_f1
from evidence_rag.pages import human_boxes, page_text, picture
from evidence_rag.settings import DATASETS, EDGE, PROJECT, SEED
from evidence_rag.show import in_percent, reply_data

from .common import read
from .hiding import families, hidden_pages
from .outcomes import RIGHT
from .report import relative_visible
from .state import begin

GROUPS = {"right place": 8, "wrong place": 4, "wrongly not found": 2, "rightly not found": 4,
          "wrongly answered": 2}
WIDTH = 1000                                   # pixels of the page pictures
# Start of a question whose shown sentence is false although it passed all checks: the marked text says that
# the F-14 shuts down its right engine, and it does not say so about the AV-8.
FALSE_SENTENCE = "F-14 vs AV-8"


def end_of(reply, question: Question, library, hidden: bool) -> tuple[str, float]:
    """How this example ended, and the agreement of the first box with the human boxes."""
    if hidden:
        return ("wrongly answered" if reply.found else "rightly not found"), 0.0
    if not reply.found:
        return "wrongly not found", 0.0
    place = reply.places[0]
    label, f1 = question.labels.get(library.pages[place.page].pid), 0.0
    if label and label.zones:
        zones = human_boxes(label, library.layouts[place.page])
        f1 = best_annotator(zone_f1, [m.box for m in place.found.marks], zones)
    return ("right place" if f1 >= RIGHT else "wrong place"), f1


def closest_person(label: Label, page: PageLayout, place: Place) -> list[Box]:
    """The boxes of the person who agrees best with the system, in points."""
    return max(human_boxes(label, page).values(),
               key=lambda zone: zone_f1([m.box for m in place.found.marks], zone))


def note(end: str, f1: float, page: int | None, situation: str, question: Question, library) -> str:
    """What people marked, below the answer. `page` is the first page of the reply, if there is one."""
    titles = sorted({p.doc for p in library.pages if p.pid in question.labels})
    removed = "the pages that people marked and their neighbours were removed"
    if situation == "topic missing":
        removed = "all documents with the answer and their relatives were removed"
        if relative_visible(titles):
            removed = ("all documents with the answer were removed, but a relative stayed visible. It "
                       "belongs to the same manual, and the program did not notice this, because its file "
                       "has another name")
    where = "; ".join(f"{t.replace('_', ' ')}, page {', '.join(numbers)}" for t in titles for numbers in [[
        str(p.number + 1) for p in library.pages if p.doc == t and p.pid in question.labels]])
    if end == "wrong place" and library.pages[page].pid in question.labels:
        return ("The page is right, but the mark is not: its agreement with the box of people (F1) is "
                f"{f1:.2f}, and {RIGHT} is needed.")
    return {
        "right place": f"People marked this page as well. Agreement of the boxes (F1): {f1:.2f}; "
                       "1 would be the same area.",
        "wrong place": f"This is a wrong place. People marked: {where}.",
        "wrongly not found": f"The system should have found it. People marked: {where}.",
        "rightly not found": f"Correct: for this example {removed}.",
        "wrongly answered": f"This counts as a mistake: for this example {removed}. The page may still help, "
                            "because people did not mark every page."}[end]


def notice(measured: dict, listed: list[dict], replies: list[dict]) -> str:
    """The text above the examples. `measured` holds how often each end really happens."""
    shares = ", ".join(f"{100 * measured[key][0]:.0f} ended {how}" for key, how in (
        ("right place", "at the right place"), ("wrong place", "at a wrong place"),
        ("not found", "with “not found”")))
    shown = [q["text"] for q in listed if any(s["proven"] for s in replies[q["reply"]]["sentences"])]
    example = f", as in “{FALSE_SENTENCE} …”" if any(t.startswith(FALSE_SENTENCE) for t in shown) else ""
    return ("Real results, drawn at random inside each group. The size of the groups is fixed and does not "
            f"show how often each case happens. Of 100 English questions with an answer, {shares}. “Right "
            "place” speaks about the page and the box, not about the short answer: a false sentence can pass "
            f"all checks{example}. Questions and boxes of people: ViDoRe v3, CC BY 4.0; only the boxes of "
            "the closest person are shown.")


def write_all(assistant: Assistant, replies: list, library, threads: int) -> None:
    """All short answers after all searches: together their models need more memory than 8 GB leave free."""
    assistant.text = assistant.sentences = assistant.translator = assistant.reader = None
    library.words = library.passages = library.find.tokens = library.find.pictures = None
    gc.collect()
    assistant.support, assistant.writer = SupportModel(threads=threads), Writer(threads=threads).__enter__()
    for reply in replies:
        start = time.perf_counter()
        assistant.write(reply, library)
        reply.seconds["write and check"] = time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=DATASETS)
    parser.add_argument("--images", action="store_true", help="also use the pictures of the pages")
    parser.add_argument("--no-answers", action="store_true")
    parser.add_argument("--out", type=Path, default=PROJECT / "docs" / "examples")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    begin(args.name)
    questions, pages = load_questions(args.name), load_pages(args.name)
    assistant = Assistant([args.name], EDGE if args.images else None, False, args.threads, MAY_REFUSE)
    left, chosen, replies, rng = dict(GROUPS), [], [], np.random.default_rng(SEED)
    try:
        library = assistant.libraries[args.name]
        family = families(pages, [page_text(layout)[0] for layout in library.layouts])
        for turn, number in enumerate(rng.permutation(len(questions))):
            question = questions[number]
            language = ("en", "de")[(turn // 4) % 2]               # both languages in every situation
            situation = ("complete", "proof missing", "complete", "topic missing")[turn % 4]
            hidden = None if situation == "complete" else hidden_pages(situation, question, pages, family)
            reply = assistant.ask(question.text[language], args.name, answer=False, hidden=hidden,
                                  language=language)
            end, f1 = end_of(reply, question, library, hidden is not None)
            if not left[end]:
                continue
            left[end] -= 1
            chosen.append((reply, end, f1, situation, question))
            if not any(left.values()):
                break
        if not args.no_answers:
            write_all(assistant, [c[0] for c in chosen if c[0].found], library, args.threads)
        for reply, end, f1, situation, question in chosen:
            data = reply_data(assistant, args.name, reply)
            first = reply.places[0].page if reply.found else None
            data |= {"end": end, "note": note(end, f1, first, situation, question, library)}
            for place, found in zip(data["places"], reply.places):
                label = question.labels.get(pages[place["page"]].pid)
                if label and label.zones:
                    place["people"] = [in_percent(b, place["width"], place["height"])
                                       for b in closest_person(label, library.layouts[found.page], found)]
                place["image"] = f"pages/{place['page']}.webp"
            replies.append(data)
    finally:
        assistant.close()
    order = sorted(range(len(replies)), key=lambda i: list(GROUPS).index(replies[i]["end"]))
    # one of each kind first, then the rest
    order.sort(key=lambda i: sum(replies[j]["end"] == replies[i]["end"] for j in range(i)))
    replies = [replies[i] for i in order]
    listed = [{"language": r["language"], "text": r["question"], "end": r["end"], "reply": i}
              for i, r in enumerate(replies)]
    (args.out / "pages").mkdir(parents=True, exist_ok=True)
    needed = {p["page"] for r in replies for p in r["places"]}
    for page in sorted(needed):
        image = picture(args.name, pages[page]).convert("RGB")
        image.thumbnail((WIDTH, 2 * WIDTH))
        image.save(args.out / "pages" / f"{page}.webp", quality=72, method=6)
    library = {"name": args.name, "title": TITLES[args.name], "pages": len(pages),
               "documents": len({p.doc for p in pages}), "questions": listed}
    tag = "_pictures" if args.images else ""
    measured = read(args.name, f"outcomes{tag}")["languages"]["en"]["methods"]["judge"]["ends"]["complete"]
    data = {"notice": notice(measured, listed, replies), "libraries": [library], "replies": replies}
    (args.out / "examples.js").write_text(
        "window.EXAMPLES = " + json.dumps(data, ensure_ascii=False, indent=1) + ";\n", encoding="utf-8")
    html = (WEB / "index.html").read_text(encoding="utf-8")
    html = html.replace("<!-- PREPARED EXAMPLES -->", '<script src="examples.js"></script>')
    (args.out / "index.html").write_text(html, encoding="utf-8")
    for file in ("app.js", "style.css"):
        shutil.copyfile(WEB / file, args.out / file)
    print(f"{len(replies)} examples, {len(pages)} pages searched, missing: "
          f"{ {k: v for k, v in left.items() if v} }")


if __name__ == "__main__":
    main()
