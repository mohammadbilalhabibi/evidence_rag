"""Draws the two charts of the README and looks closer at the wrong places (results/details.json).

    python -m experiments.figures [--same-text]

docs/ends.png       how 100 questions end; the wrong places are split by what is wrong
docs/refusing.png   what does it bring to say "not found" more often?

It also compares the questions of people with those of a language model, the confidence with the truth and the
judge with the joined rank of the search, and it counts what a missed relative changed ("topic missing").
All this was computed after the final test from stored results; no setting depends on it.
"""

import argparse
import json
import re
from collections import Counter

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from evidence_rag.bm25 import BM25, words
from evidence_rag.data import load_pages, load_questions
from evidence_rag.metrics import auroc, interval, interval_of, zone_f1
from evidence_rag.pages import human_boxes, layouts, page_text
from evidence_rag.regions import middle_inside
from evidence_rag.settings import PROJECT, RESULTS, SEED

from .common import RIGHT, question_has_kind, read, table
from .hiding import title
from .outcomes import Trials, chances_file, limit_for, separation
from .outcomes import ends as ends_of
from .report import DOMAINS, ITS_MANUAL, LANGUAGES, MISSED, PROMPTS, outcomes, relative_visible
from .state import FINAL, begin
from .trials import SITUATIONS, load_trials

INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
LINES = {"judge": ("judge with all signals", "#257de0"),
         "BM25, best score per question length": ("best BM25 score alone", "#f47230")}
ENDS = {"right place": "#257de0", "right page, wrong box": "#fbd3ba", "right document, wrong page": "#f49a63",
        "wrong document": "#c2500f", "not found": "#dcdcdc"}
LIGHT = {"right place", "wrong document"}                          # white numbers on these colours


class Look:
    """What happened to every question of one collection in one language, all documents being there."""

    def __init__(self, name: str, language: str) -> None:
        self.questions, self.pages = load_questions(name), load_pages(name)
        document = {p.pid: p.doc for p in self.pages}
        t = Trials(load_trials(name, language, False))
        saved = np.load(chances_file(name, language, False))
        top, row = t.best(saved["chance"])
        best = row[0]
        self.best = t.columns["page"][best].astype(int)
        self.chance, self.answered = top[0], top[0] >= saved["limit"]
        self.right = t.right[best].astype(bool)
        self.page = t.columns["labelled"][best].astype(bool)           # people marked this page
        self.document = np.array([self.pages[p].doc in {document[pid] for pid in q.labels}
                                  for p, q in zip(self.best, self.questions)])

    def ends(self) -> dict[str, float]:
        """Share of the questions with each end."""
        said = self.answered
        found = [said & self.right, said & self.page & ~self.right, said & self.document & ~self.page,
                 said & ~self.document, ~said]
        return {end: round(float(v.mean()), 4) for end, v in zip(ENDS, found)}

    def reached(self) -> dict[str, tuple[float, float, float]]:
        """How near do the answers come? Shares of all questions; every step contains the next one."""
        said = self.answered
        return {"right document": interval(said & self.document), "right page": interval(said & self.page),
                "right place": interval(said & self.right)}

    def steps(self, some: np.ndarray) -> dict[str, tuple[float, float, float] | int]:
        """Where are the questions lost? The first three steps do not ask the judge for its limit."""
        said = self.answered
        return {"questions": int(some.sum()), "right document": interval(self.document[some]),
                "labelled page": interval(self.page[some]),
                "right box on a labelled page": interval(self.right[some & self.page]),
                "right place": interval((said & self.right)[some]),
                "wrong place": interval((said & ~self.right)[some]), "not found": interval(~said[some]),
                "right among the answers": interval(self.right[some & said])}


def confidence(look: Look) -> dict:
    """What the judge promised for the given answers, and how many of them are right."""
    said = look.answered
    return {"answers": int(said.sum()), "promised": round(float(look.chance[said].mean()), 4),
            "right": interval(look.right[said])}


def whole_documents(look: Look, draws: int = 2000) -> dict[str, tuple[float, float, float]]:
    """The intervals if whole documents are drawn instead of single questions."""
    document = {p.pid: p.doc for p in look.pages}
    main = [Counter(document[pid] for pid in q.labels).most_common(1)[0][0] for q in look.questions]
    groups = [np.flatnonzero(np.array(main) == d) for d in sorted(set(main))]
    good, said, rng = look.answered & look.right, look.answered, np.random.default_rng(SEED)
    values = []
    for _ in range(draws):
        some = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        values.append((good[some].mean(), good[some].sum() / max(1, said[some].sum())))
    low, high = np.percentile(values, [2.5, 97.5], axis=0)
    now = good.mean(), good.sum() / max(1, said.sum())
    return {label: tuple(round(float(v), 4) for v in (now[i], low[i], high[i]))
            for i, label in enumerate(("right place", "right among the answers"))}


def judged(name: str, language: str) -> tuple[Trials, np.ndarray, float]:
    """The stored candidate pages of all questions, the chance that the judge gave them, and its limit."""
    saved = np.load(chances_file(name, language, False))
    return Trials(load_trials(name, language, False)), saved["chance"], float(saved["limit"])


def visible_relative(name: str = FINAL) -> dict:
    """Topic missing: what changes if the relative that stayed visible (report.MISSED) does not count?

    "without these questions": the other questions, which are another group. "without its pages": the pages
    of the relative are taken out of the stored ten best pages. No eleventh page moves up, so this is an
    estimate and not a new run.
    """
    from .answers import ANSWERED
    questions, pages = load_questions(name), load_pages(name)
    document = {p.pid: p.doc for p in pages}
    left = np.array([relative_visible({document[pid] for pid in q.labels}) for q in questions])
    family = np.array([p.doc == MISSED or title(p.doc) == ITS_MANUAL for p in pages])
    drawn = np.random.default_rng(SEED).permutation(len(questions))[:ANSWERED]        # as in answers.py
    out: dict = {"questions": [int(left.sum()), len(questions)],
                 "of the questions with short answers": [int(left[drawn].sum()), len(drawn)]}
    wrong, less, to_it = [], [], []
    for language in LANGUAGES:
        t, chance, limit = judged(name, language)
        page = t.columns["page"].astype(int)
        top, row = t.best(chance)
        without = t.best(np.where((t.situation == 1) & left[t.question] & family[page], -np.inf, chance))[0]
        wrong.append(top[1] >= limit)
        less.append(without[1] >= limit)
        to_it.append(wrong[-1] & left & family[page[row[1]]])
        out[language] = {
            "wrong answers that point to it": counted(to_it[-1], wrong[-1]),
            "the same, questions with short answers": counted(to_it[-1][drawn], wrong[-1][drawn]),
            "wrongly answered": three_ways(wrong[-1], less[-1], left, np.arange(len(left))),
            "AUROC": {label: separation(values)["topic missing"] for label, values in (
                ("as measured", top), ("without these questions", top[:, ~left]),
                ("without its pages", without))}}
    number = np.concatenate([np.arange(len(left))] * len(LANGUAGES))
    out["both languages"] = {
        "wrong answers that point to it": counted(np.concatenate(to_it), np.concatenate(wrong)),
        "wrongly answered": three_ways(np.concatenate(wrong), np.concatenate(less), left[number], number)}
    return out


def counted(some: np.ndarray, every: np.ndarray) -> list[int]:
    return [int(some.sum()), int(every.sum())]


def three_ways(wrong: np.ndarray, less: np.ndarray, left: np.ndarray, number: np.ndarray) -> dict:
    """Share of wrong answers with intervals; `number` is the question of every value."""
    return {"as measured": interval(wrong, number),
            "without these questions": interval(wrong[~left], number[~left]),
            "without its pages": interval(less, number)}


def joined_rank() -> dict:
    """The joined rank of the search as the only confidence; its limit follows the same rule as all others.

    For a fair comparison the judge may then give only as many answers as the joined rank does.
    """
    own = [t.best(t.columns["fused"])[0] for t, _, _ in (judged("hr", language) for language in LANGUAGES)]
    limit = limit_for(np.concatenate(own, axis=1))
    out: dict = {"limit": limit}
    for name in DOMAINS:
        out[name], gains = {}, []
        for language in LANGUAGES:
            t, chance, _ = judged(name, language)
            alone, (top, row) = t.best(t.columns["fused"])[0], t.best(chance)
            first = t.right[(t.columns["place"] == 0) & (t.situation == 0)]        # first page of the search
            right, said = t.right[row[0]], alone[0] >= limit
            mine = top[0] >= np.sort(top[0])[-int(said.sum())]
            gains.append(right.astype(float) - first)
            out[name][language] = {
                "AUROC": separation(alone), "ends": ends_of(alone, first, limit),
                "AUROC, judge minus joined rank": {
                    SITUATIONS[s]: gain(top[0], top[s], alone[0], alone[s]) for s in (1, 2)},
                "same number of answers": {
                    "answers": counted(said, mine), "joined rank": float(first[said].mean()),
                    "judge": float(right[mine].mean()),
                    "judge minus joined rank": interval_of(
                        lambda i, r=right, m=mine, f=first, a=said: r[i][m[i]].mean() - f[i][a[i]].mean(),
                        t.count)},
                "nothing refused, judge minus order of the search": interval(gains[-1])}
        number = np.concatenate([np.arange(len(g)) for g in gains])
        out[name]["both languages"] = {
            "nothing refused, judge minus order of the search": interval(np.concatenate(gains), number)}
    return out


def gain(top: np.ndarray, missing: np.ndarray, top_alone: np.ndarray, missing_alone: np.ndarray) -> tuple:
    """How much better does the judge separate questions with and without proof than the joined rank?"""
    return interval_of(lambda i: auroc(top[i], missing[i]) - auroc(top_alone[i], missing_alone[i]),
                       len(top), 1000)


def proven_replies(name: str, language: str) -> dict[str, list[int]]:
    """How many of the replies got a proven sentence, in each case: [27, 68]."""
    prompt = PROMPTS[read("hr", "compare")["decisions"]["3 prompt"]["chosen"]]
    result = read(name, f"answers_{language}{prompt}")
    shares = result["questions with a proven sentence"]
    return {case: [round(shares[case][0] * result["questions"]), result["checks"][case]["questions"]]
            for case in SITUATIONS}


def by_author(name: str) -> dict:
    """Questions by people and by a language model, compared step by step and inside the same kind."""
    questions, pages = load_questions(name), load_pages(name)
    people = np.array([q.by_people for q in questions])
    groups = {"people": people, "a language model": ~people}
    looks = {language: Look(name, language) for language in LANGUAGES}
    out: dict = {"steps": {language: {who: look.steps(some) for who, some in groups.items()}
                           for language, look in looks.items()}}
    first = {}
    for system, label in {"bm25": "BM25", "colbert": "ColBERT", "e5": "e5-small",
                          "vision1024": "page image"}.items():
        best = table(name, system, "en").argmax(1)
        hit = np.array([pages[p].pid in q.labels for p, q in zip(best, questions)])
        first[label] = {who: interval(hit[some]) for who, some in groups.items()}
    out["first page labelled, one method alone"] = first
    good = looks["en"].answered & looks["en"].right
    kinds = {kind: np.array([question_has_kind(q, kind) for q in questions])
             for kind in ("text only", "table", "picture")}
    count = np.array([len(q.labels) for q in questions])
    kinds |= {"one labelled page": count == 1, "several labelled pages": count > 1}
    out["right places and questions"] = {
        kind: {who: [int(good[some & has].sum()), int((some & has).sum())] for who, some in groups.items()}
        for kind, has in kinds.items()}
    there = words_there(name)
    out["share of the question words on the best labelled page"] = {
        who: round(float(np.median(there[some])), 4) for who, some in groups.items()}
    definite = how_definite(name)
    out["both passes say definite or both say broad"] = round(float(np.mean(
        [(one[0] in "AB") == (two[0] in "AB") for one, two in two_passes(name)])), 4)
    out["how definite: right places and questions"] = {
        kind: {who: [int(good[some & (definite == kind)].sum()), int((some & (definite == kind)).sum())]
               for who, some in groups.items()} for kind in ("definite", "between", "broad")}
    parts = np.digitize(there, [0.45, 0.65])
    mixed = {"as measured": np.zeros(len(good), int),
             "same mix of definite and broad": definite == "definite",
             "same mix, also of the words": 3 * (definite == "definite") + parts}
    out["right places, people minus language model"] = {
        label: interval_of(lambda some, c=cells: gap(good[some], people[some], c[some]), len(good))
        for label, cells in mixed.items()}
    return out


def gap(good: np.ndarray, people: np.ndarray, cells: np.ndarray) -> float:
    """People minus language model, if the questions of people were spread over the cells like the others."""
    total = count = 0.0
    for cell in np.unique(cells):
        ours, theirs = good[(cells == cell) & people], good[(cells == cell) & ~people]
        if len(ours) and len(theirs):
            total += len(theirs) * (ours.mean() - theirs.mean())
            count += len(theirs)
    return total / count if count else float("nan")


def two_passes(name: str) -> list[list[str]]:
    """The marks of both passes for every question, for example ["A1", "C3"]."""
    passes = json.loads((RESULTS / "question_kinds.json").read_text(encoding="utf-8"))["the two passes"]
    return [marks.split() for marks in passes[name]]


def how_definite(name: str) -> np.ndarray:
    """definite, broad or between, from the two passes in results/question_kinds.json."""
    out = []
    for one, two in two_passes(name):
        clear = [mark[0] in "AB" for mark in (one, two)]
        lost = [mark[1] == "3" for mark in (one, two)]                 # it does not tell where to look
        out.append("definite" if all(clear) and not any(lost)
                   else "broad" if not any(clear) or all(lost) else "between")
    return np.array(out)


def same_text(name: str) -> dict:
    """What if the program marks the same text as people did, but on a page without a label?

    Manuals repeat whole paragraphs. A page counts if it holds at least 80 % of the word sequences (six words
    each) in a human box; the blocks with these words are then the place that the mark has to fit.
    """
    from .answers import places
    questions, pages, sheets = load_questions(name), load_pages(name), layouts(name)
    where, look = {p.pid: i for i, p in enumerate(pages)}, Look(name, "en")
    repeated: dict[int, list[set]] = {}
    for i in np.flatnonzero(~look.page):
        here = sequences(page_text(sheets[look.best[i]])[0])
        for pid, label in questions[i].labels.items():
            sheet = sheets[where[pid]]
            for boxes in human_boxes(label, sheet).values():
                inside = [sequences(b.text) for b in sheet.blocks
                          if any(middle_inside(b.box, box) for box in boxes)]
                text = set().union(*inside)
                if len(text) >= 8 and len(text & here) >= 0.8 * len(text):
                    repeated.setdefault(int(i), []).append(text)
    also = np.zeros(len(questions), bool)
    for task in places(name, "en", False, sorted(repeated), ["complete"]) if repeated else []:
        i, sheet = task["question"], sheets[look.best[task["question"]]]
        marks = [box for page, box in task["origin"] if page == look.best[i]]
        for text in repeated[i]:
            twin = [b.box for b in sheet.blocks if (s := sequences(b.text)) and len(s & text) >= 0.5 * len(s)]
            also[i] |= bool(twin) and zone_f1(marks, twin) >= RIGHT
    said = look.answered
    return {"the text of a human box repeated on the chosen page": len(repeated),
            "marked well": int(also.sum()),
            "right place as measured": interval(said & look.right),
            "right place if the same text counts": interval(said & (look.right | also))}


def sequences(text: str, n: int = 6) -> set[tuple[str, ...]]:
    """All sequences of n words, without punctuation."""
    parts = re.findall(r"\w+", text.lower())
    return {tuple(parts[i:i + n]) for i in range(len(parts) - n + 1)}


def words_there(name: str) -> np.ndarray:
    """How much of each question stands on its best labelled page; rare words count more."""
    questions, pages = load_questions(name), load_pages(name)
    texts = [page_text(page)[0] for page in layouts(name, pages)]
    search, where = BM25(texts), {p.pid: i for i, p in enumerate(pages)}
    share = []
    for q in questions:
        weight = {word: search.weight(word) for word in set(words(q.text["en"]))}
        there = [set(words(texts[where[pid]])) for pid in q.labels]
        share.append(max(sum(w for word, w in weight.items() if word in page) for page in there)
                     / sum(weight.values()))
    return np.array(share)


def details() -> dict:
    """All closer looks; every one only reads stored results."""
    data: dict = {part: {} for part in (
        "ends", "how near the answers come", "confidence of the given answers", "whole documents drawn",
        "proven sentences and replies", "by author")}
    for name in DOMAINS:
        begin(name)
        looks = {language: Look(name, language) for language in LANGUAGES}
        data["ends"][name] = {language: look.ends() for language, look in looks.items()}
        data["how near the answers come"][name] = {k: v.reached() for k, v in looks.items()}
        data["confidence of the given answers"][name] = {k: confidence(v) for k, v in looks.items()}
        data["whole documents drawn"][name] = {k: whole_documents(v) for k, v in looks.items()}
        data["proven sentences and replies"][name] = {k: proven_replies(name, k) for k in LANGUAGES}
        data["by author"][name] = by_author(name)
    return data | {"a relative stayed visible": visible_relative(), "joined rank alone": joined_rank()}


def ends() -> None:
    """One bar of 100 questions for each collection and language."""
    path = RESULTS / "details.json"
    if all(chances_file(name, "en", False).exists() for name in DOMAINS):      # without data: old numbers
        path.write_text(json.dumps(details(), indent=1) + "\n", encoding="utf-8", newline="\n")
    data = json.loads(path.read_text(encoding="utf-8"))["ends"]
    figure, axis = plt.subplots(figsize=(9.4, 3.5))
    rows = [(name, language) for name in DOMAINS for language in LANGUAGES]
    places = [0, 0.8, 2, 2.8]                                      # a gap between the two collections
    for (name, language), y in zip(rows, places):
        left = 0.0
        for end, colour in ENDS.items():
            width = 100 * data[name][language][end]
            axis.barh(y, width, 0.62, left, color=colour, edgecolor="white", linewidth=2,
                      label=end if y == 0 else None)
            axis.text(left + width / 2, y, f"{width:.0f}", ha="center", va="center", fontsize=10.5,
                      color="white" if end in LIGHT else INK)
            left += width
    axis.set_yticks(places, [f"{DOMAINS[name]}, {LANGUAGES[language]}" for name, language in rows])
    axis.tick_params(axis="y", length=0, labelcolor=INK)
    axis.set_xticks([])
    axis.set_xlim(0, 100)
    axis.set_ylim(3.3, -0.5)
    axis.spines[:].set_visible(False)
    figure.legend(frameon=False, loc="upper center", ncol=5, columnspacing=1.2, handlelength=1,
                  handleheight=1)
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    figure.savefig(PROJECT / "docs" / "ends.png", dpi=160, metadata={"Software": None})
    plt.close(figure)


def refusing() -> None:
    """One panel per domain, one line per kind of confidence."""
    names = [name for name in DOMAINS if outcomes(name)]
    figure, axes = plt.subplots(1, len(names), figsize=(4.7 * len(names), 3.7), sharey=True, squeeze=False)
    for axis, name in zip(axes[0], names):
        methods = outcomes(name)["languages"]["en"]["methods"]
        for method, (label, colour) in LINES.items():
            table = methods[method]["trade-off"]
            x = [100 * line["refused"] for line in table]
            value, low, high = zip(*([100 * v for v in line["right among the answers"]] for line in table))
            axis.fill_between(x, low, high, color=colour, alpha=0.10, linewidth=0)
            axis.plot(x, value, color=colour, linewidth=2, marker="o", markersize=6, label=label,
                      markeredgecolor="white", markeredgewidth=1.5)
            axis.annotate(f"{value[-1]:.0f}", (x[-1], value[-1]), (7, -4), textcoords="offset points")
        axis.set_title(DOMAINS[name], loc="left", fontsize=11.5, color=INK)
        axis.set_xlabel("English questions with the reply “not found”, %")
        axis.set_ylim(0, 100)
        axis.set_xlim(-2, 56)
        axis.grid(axis="y", color=GRID, linewidth=1)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#bdbdbd")
        axis.tick_params(length=0)
    axes[0][0].set_ylabel("answers at the right place, %")
    axes[0][0].legend(frameon=False, loc="lower left")
    figure.tight_layout()
    figure.savefig(PROJECT / "docs" / "refusing.png", dpi=160, metadata={"Software": None})
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--same-text", action="store_true",
                        help="only count the same text on pages without a label (results/same_text.json)")
    if parser.parse_args().same_text:
        found = {name: same_text(name) for name in DOMAINS}
        (RESULTS / "same_text.json").write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8",
                                                newline="\n")
        print(json.dumps(found, indent=1))
        return
    matplotlib.use("Agg")
    matplotlib.rcParams |= {"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK,
                            "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT}
    (PROJECT / "docs").mkdir(exist_ok=True)
    ends()
    refusing()
    print("docs/ends.png, docs/refusing.png")


if __name__ == "__main__":
    main()
