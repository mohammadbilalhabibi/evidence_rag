"""A page for a person who checks a part of the results. The page does not show what the program thinks.

    python -m experiments.review build --answers industrial --pages hr --out review
    python -m experiments.review count review/review.json

Part 1: 40 answers. Is everything in the answer really in the marked places? Does it answer the question?
Part 2: 40 questions whose labelled pages were hidden. Does the best remaining page contain the answer
after all? People did not label every page, so this shows how strict the test "proof missing" is.

`count` compares the person with the automatic checks and writes results/review.json.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from evidence_rag.app import MAY_REFUSE
from evidence_rag.check import SupportModel
from evidence_rag.data import Page, load_pages, load_questions
from evidence_rag.pages import picture, stamp
from evidence_rag.settings import CACHE, DATASETS, RESULTS, SEED

from .answers import ANSWERED, checked, places, write
from .common import spread
from .state import begin

MANY = 40
KEY = CACHE / "review_key.json"                # what the program thinks; only for `count`


def title(page: Page) -> str:
    return f"{page.doc.replace('_', ' ')}, page {page.number + 1}"


def marked_picture(name: str, page: int, boxes: list, path: Path, crop: bool) -> None:
    """The page with its boxes, or only the part around the boxes in a larger size."""
    image = picture(name, load_pages(name)[page]).convert("RGB")
    k = 200 / 72
    draw = ImageDraw.Draw(image)
    for x0, y0, x1, y1 in boxes:
        draw.rectangle((x0 * k, y0 * k, x1 * k, y1 * k), outline=(226, 150, 20), width=5)
    if crop:
        x0, y0 = min(b[0] for b in boxes) * k - 60, min(b[1] for b in boxes) * k - 60
        x1, y1 = max(b[2] for b in boxes) * k + 60, max(b[3] for b in boxes) * k + 60
        image = image.crop((int(max(0, x0)), int(max(0, y0)), int(min(image.width, x1)),
                            int(min(image.height, y1))))
    image.thumbnail((1200, 1700), Image.Resampling.LANCZOS)
    image.save(path, "WEBP", quality=80)


def answer_items(name: str, files: Path, with_pictures: bool) -> tuple[list[dict], dict]:
    """Half of the answers in English, half in German, drawn at random."""
    begin(name)
    questions, pages, support = load_questions(name), load_pages(name), SupportModel(threads=2)
    some = np.random.default_rng(SEED).permutation(len(questions))[:ANSWERED].tolist()
    items, key = [], {}
    for language, many in (("en", MANY // 2), ("de_en", MANY - MANY // 2)):
        tasks = [t for t in places(name, language, with_pictures, some, ["complete"]) if t["answers"]]
        rows = [checked(r, support) for r in write(name, questions, language, tasks, 2, MAY_REFUSE)]
        rows = [r for r in rows if r["sentences"]]
        for n in np.random.default_rng(SEED).permutation(len(rows))[:many]:
            r, number = rows[n], f"a{len(items) + 1}"
            pictures = []
            for page in dict.fromkeys(p for p, _ in r["origin"]):
                file = f"{number}_{page}.webp"
                marked_picture(name, page, [b for p, b in r["origin"] if p == page], files / file, crop=True)
                pictures.append({"file": file, "title": title(pages[page])})
            items.append({"id": number, "question": questions[r["question"]].text[language[:2]],
                          "answer": " ".join(s["text"] + "".join(f" [{c}]" for c in s["cites"])
                                             for s in r["sentences"]),
                          "pieces": r["pieces"], "pictures": pictures})
            key[number] = {"all": all(s["all"] for s in r["sentences"]),
                           "numbers": all(s["numbers"] for s in r["sentences"]),
                           "agrees": all(s["agrees"] for s in r["sentences"]), "language": language[:2]}
    return items, key


def page_items(name: str, files: Path, pictures: bool) -> tuple[list[dict], dict]:
    """The best page that is left when the labelled pages and their neighbours are hidden."""
    from .outcomes import judged_pages
    begin(name)
    questions, pages = load_questions(name), load_pages(name)
    judged, limit = judged_pages(name, "en", pictures)
    trials = np.load(CACHE / name / f"trials_en{'_pictures' if pictures else ''}.npz")
    items, key = [], {}
    for i in np.random.default_rng(SEED).permutation(len(questions))[:MANY]:
        page, chance = judged["proof missing"][i][0]
        number, q = f"p{len(items) + 1}", questions[i]
        assert not trials["labelled"][(trials["situation"] == 2) & (trials["page"] == page)
                                      & (trials["question"] == i)].any()
        marked_picture(name, page, [], files / f"{number}.webp", crop=False)
        items.append({"id": number, "question": q.text["en"], "answer": q.answer,
                      "pictures": [{"file": f"{number}.webp", "title": title(pages[page])}]})
        key[number] = {"above the limit": bool(chance >= limit)}
    return items, key


def build(args: argparse.Namespace) -> None:
    files = args.out / "pictures"
    files.mkdir(parents=True, exist_ok=True)
    answers, key = answer_items(args.answers, files, args.pictures)
    pages, more = page_items(args.pages, files, args.pictures)
    build_number = stamp(answers, pages)
    KEY.write_text(json.dumps({"build": build_number, "answers": args.answers, "pages": args.pages,
                               "key": key | more}, indent=1), encoding="utf-8")
    html = (Path(__file__).parent / "review.html").read_text(encoding="utf-8")
    data = json.dumps({"build": build_number, "answers": answers, "pages": pages}, ensure_ascii=False)
    (args.out / "review.html").write_text(html.replace("/*DATA*/null", data.replace("</", "<\\/")),
                                          encoding="utf-8")
    print(f"{len(answers)} answers and {len(pages)} pages: {args.out / 'review.html'}")


def count(args: argparse.Namespace) -> None:
    """Agreement between the person and the program."""
    said, note = json.loads(args.file.read_text(encoding="utf-8")), json.loads(KEY.read_text("utf-8"))
    if said.pop("build", None) != note["build"]:
        sys.exit("this file belongs to another version of the page")
    key = note["key"]
    answers = {k: v for k, v in said.items() if k.startswith("a") and v.get("supported") in ("yes", "no")}
    unsure = sum(k.startswith("a") and v.get("supported") == "unsure" for k, v in said.items())
    pages = {k: v for k, v in said.items() if k.startswith("p") and "contains" in v}
    out: dict = {"answers read": len(answers) + unsure, "answers from": note["answers"],
                 "cannot tell": unsure, "pages read": len(pages), "pages from": note["pages"]}
    if answers:
        person = np.array([v["supported"] == "yes" for v in answers.values()])
        program = np.array([key[k]["all"] for k in answers])
        out |= {"everything in the answer is in the marked places": spread(person),
                "person and automatic checks agree": spread(person == program),
                "checks passed, but the person disagrees": int((program & ~person).sum()),
                "checks failed, but the person is satisfied": int((~program & person).sum())}
    # the second question counts also if the first one was "cannot tell"
    helps = [v["answers"] for k, v in said.items()
             if k.startswith("a") and v.get("answers") in ("yes", "partly", "no")]
    if helps:
        out |= {"answers the question": spread([v == "yes" for v in helps]),
                "answers the question at least partly": spread([v != "no" for v in helps])}
    if pages:
        said_so = [v["contains"] for v in pages.values()]
        out |= {"remaining page contains the answer": spread([v == "yes" for v in said_so]),
                "remaining page contains it at least partly": spread([v != "no" for v in said_so])}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "review.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    print("now run: python -m experiments.report")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    one = commands.add_parser("build")
    one.add_argument("--answers", choices=DATASETS, default="industrial")
    one.add_argument("--pages", choices=DATASETS, default="hr")
    one.add_argument("--pictures", action="store_true", help="results with the image model")
    one.add_argument("--out", type=Path, default=Path("review"))
    one.set_defaults(run=build)
    two = commands.add_parser("count")
    two.add_argument("file", type=Path)
    two.set_defaults(run=count)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
