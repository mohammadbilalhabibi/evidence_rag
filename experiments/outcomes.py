"""How does every question end: right place, wrong place or "not found"?

    python -m experiments.outcomes hr

right place    the first page is labelled, and the box fits a human box (F1 of at least 0.35; four of
               five pairs of people reach this value with each other). A labelled page on which nobody
               drew a box can not be the right place
wrong place    another page, or the right page with a wrong box
not found      the confidence is below the limit

The limit follows one rule: if the documents about a topic are not in the collection, at most one in
five questions may get an answer (English and German questions together). On HR every question is judged
by a model that was trained on other documents. The final judge and all limits are saved and used for
the other domain without a change.
"""

import argparse
import sys
from collections.abc import Callable

import numpy as np

from evidence_rag.data import load_questions
from evidence_rag.metrics import auroc, interval_of
from evidence_rag.refuse import Judge
from evidence_rag.settings import CACHE, DATASETS

from .common import RIGHT, read, save, spread
from .state import begin, signal_state, trained
from .trials import SITUATIONS, load_trials

WRONG_ANSWERS = 0.20                           # allowed if the topic is missing
STRENGTH = 0.001                               # strong penalty: many signals with small weights
LANGUAGES = ("en", "de_en")
KEYS = ("question", "situation", "place", "page", "labelled", "f1")
REFUSED = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)       # shares of refused questions for the trade-off table
SIMPLE = {"BM25, best score per question length": "bm25_score", "e5-small, best similarity": "e5_score",
          "ColBERT, best score": "colbert_score", "page image, best score": "vision_score"}


class Trials:
    """Candidate pages of all questions in all situations; every row is one page."""

    def __init__(self, columns: dict[str, np.ndarray]):
        self.made_from = str(columns.get("made_from", ""))
        self.columns = columns = {k: v for k, v in columns.items() if k != "made_from"}
        self.question, self.situation = columns["question"], columns["situation"]
        self.right = columns["labelled"] & (columns["f1"] >= RIGHT)
        self.names = [k for k in columns if k not in KEYS]
        self.count = int(self.question.max()) + 1

    def signals(self, names: list[str]) -> np.ndarray:
        return np.stack([self.columns[n].astype(float) for n in names], axis=1)

    def best(self, value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Highest value of every question in every situation (situations x questions) and its row.

        A question for which every page is hidden has no rows and the value minus infinity.
        """
        top = np.full((len(SITUATIONS), self.count), -np.inf)
        row = np.full(top.shape, -1)
        for i in np.argsort(value, kind="stable"):                 # the highest value is written last
            top[self.situation[i], self.question[i]] = value[i]
            row[self.situation[i], self.question[i]] = i
        return top, row


def fit_judge(all_trials: list[Trials], rows: list[np.ndarray], names: list[str]) -> Judge:
    """One judge for all languages; `rows` says which candidate pages it may learn from."""
    return Judge.fit(np.concatenate([t.signals(names)[r] for t, r in zip(all_trials, rows)]),
                     np.concatenate([t.right[r] for t, r in zip(all_trials, rows)]).astype(float),
                     names, strength=STRENGTH)


def judge_all(all_trials: list[Trials], parts: list[tuple[set[int], set[int]]],
              names: list[str]) -> list[np.ndarray]:
    """Chance of every candidate page, each from a judge that never saw questions of the same part.

    `parts` holds the questions to judge and the questions not to learn from (boxes.question_parts).
    """
    out = [np.zeros(len(t.question)) for t in all_trials]
    for own, touched in parts:
        inside = [np.isin(t.question, list(own)) for t in all_trials]
        judge = fit_judge(all_trials, [~np.isin(t.question, list(touched)) for t in all_trials], names)
        for values, t, m in zip(out, all_trials, inside):
            values[m] = judge.chance({n: t.columns[n][m] for n in names})
    return out


def separation(top: np.ndarray) -> dict[str, list[float]]:
    """AUROC of the complete collection against each reduced one; questions are drawn in pairs."""
    return {SITUATIONS[s]: [round(v, 4) for v in interval_of(
        lambda i, s=s: auroc(top[0][i], top[s][i]), top.shape[1], 1000)] for s in (1, 2)}


def ends(top: np.ndarray, right: np.ndarray, limit: float) -> dict[str, dict[str, list[float]]]:
    """Share of questions with each end, and how many of the answers point to the right place."""
    out = {}
    for s, situation in enumerate(SITUATIONS):
        answers = top[s] >= limit
        good = answers & right if s == 0 else np.zeros_like(answers)
        out[situation] = {"right place": spread(good), "wrong place": spread(answers & ~good),
                          "not found": spread(~answers)}
        if s == 0 and answers.any():
            out[situation]["right among the answers"] = spread(right[answers])
    return out


def limit_for(top: np.ndarray, allowed: float = WRONG_ANSWERS) -> float:
    """The limit that lets through at most this share of the questions whose topic is missing."""
    return float(np.quantile(top[1], 1 - allowed)) + 1e-9


def stretch(all_trials: list[Trials], chances: list[np.ndarray]) -> tuple[float, float]:
    """Factor and shift that turn the values of the judge into honest chances for the first place.

    The strong penalty keeps all values close together. The order of the values does not change.
    """
    from sklearn.linear_model import LogisticRegression
    x, y = [], []
    for t, chance in zip(all_trials, chances):
        top, row = t.best(chance)
        x.append(np.log(top[0] / (1 - top[0])))
        y.append(t.right[row[0]])
    model = LogisticRegression(C=1e3).fit(np.concatenate(x)[:, None], np.concatenate(y))
    return float(model.coef_[0, 0]), float(model.intercept_[0])


def stretched(chance: np.ndarray, factor: float, shift: float) -> np.ndarray:
    return 1 / (1 + np.exp(-(factor * np.log(chance / (1 - chance)) + shift)))


def tradeoff(top: np.ndarray, right: np.ndarray) -> list[dict]:
    """What a higher limit costs and brings: one line per share of refused questions."""
    out = []
    for share in REFUSED:
        found = ends(top, right, float(np.quantile(top[0], share)) if share else -np.inf)
        out.append({"refused": share, "right among the answers": found["complete"]["right among the answers"],
                    **{f"wrongly answered, {s}": found[s]["wrong place"] for s in SITUATIONS[1:]}})
    return out


def evaluate(t: Trials, chance: np.ndarray, limit: Callable[[str, np.ndarray], float]) -> dict:
    """All numbers of one language. `limit` gives the limit of a method."""
    top, row = t.best(chance)
    right = t.right[row[0]]
    first = (t.columns["place"] == 0) & (t.situation == 0)
    ahead = np.zeros(t.count)
    for i in np.flatnonzero(t.situation == 0):                     # is a right place among the first three?
        better = chance[(t.situation == 0) & (t.question == t.question[i])] > chance[i]
        ahead[t.question[i]] = max(ahead[t.question[i]], t.right[i] and better.sum() < 3)
    out = {"first page labelled": {"order of the search": spread(t.columns["labelled"][first]),
                                   "order of the judge": spread(t.columns["labelled"][row[0]])},
           "right place, every question answered": {"order of the search": spread(t.right[first]),
                                                    "order of the judge": spread(right)},
           "right place among the first three pages": spread(ahead),
           "methods": {"judge": {"AUROC": separation(top), "limit": round(limit("judge", top), 4),
                                 "ends": ends(top, right, limit("judge", top)),
                                 "trade-off": tradeoff(top, right)}}}
    for label, name in SIMPLE.items():                             # one score alone decides
        if name in t.columns:
            alone = t.best(t.columns[name])[0]
            out["methods"][label] = {
                "AUROC": separation(alone), "limit": round(limit(label, alone), 4),
                "ends": ends(alone, t.right[first], limit(label, alone)),
                "trade-off": tradeoff(alone, t.right[first])}
    bins = np.quantile(top[0], np.linspace(0, 1, 6))
    out["chance and truth"] = [
        [round(float(v), 4) for v in (top[0][m].mean(), right[m].mean(), m.sum())]
        for a, b in zip(bins, bins[1:]) for m in [(top[0] >= a) & (top[0] <= b)]]
    return out


def chances_file(name: str, language: str, pictures: bool):
    return CACHE / name / f"chances_{language}{'_pictures' if pictures else ''}.npz"


def judged_pages(name: str, language: str, pictures: bool,
                 most: int = 3) -> tuple[dict[str, list[list[tuple[int, float]]]], float]:
    """The best pages of every question with their chance, for each situation; and the limit."""
    t = Trials(load_trials(name, language, pictures))
    saved = np.load(chances_file(name, language, pictures))
    if len(saved["chance"]) != len(t.question) or str(saved["made_from"]) != t.made_from:
        sys.exit("the judge has not seen the present trials yet; run experiments.outcomes again")
    chance, out = saved["chance"], {s: [[] for _ in range(t.count)] for s in SITUATIONS}
    for i in np.argsort(-chance, kind="stable"):
        some = out[SITUATIONS[t.situation[i]]][t.question[i]]
        if len(some) < most:
            some.append((int(t.columns["page"][i]), float(chance[i])))
    return out, float(saved["limit"])


def main() -> None:
    from .boxes import question_parts
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=DATASETS)
    parser.add_argument("--pictures", action="store_true", help="also use the image model")
    args = parser.parse_args()
    begin(args.name)
    every = [Trials(load_trials(args.name, language, args.pictures)) for language in LANGUAGES]
    names, tag = every[0].names, "_pictures" if args.pictures else ""
    limits: dict[str, float] = {}
    if args.name == "hr":
        chances = judge_all(every, question_parts(args.name, args.pictures), names)
        judge = fit_judge(every, [np.ones(len(t.question), bool) for t in every], names)
        factor, shift = stretch(every, chances)
        chances = [stretched(c, factor, shift) for c in chances]
        judge.weights, judge.bias = judge.weights * factor, judge.bias * factor + shift
        judge.limit = limit_for(np.concatenate([t.best(c)[0] for t, c in zip(every, chances)], axis=1))
        judge.made_from = signal_state(args.pictures)
        judge.save(trained(f"judge{tag}.json"))
        limits = {label: limit_for(np.concatenate([t.best(t.columns[name])[0] for t in every], axis=1))
                  for label, name in SIMPLE.items() if name in every[0].columns}
    else:
        judge = Judge.load(trained(f"judge{tag}.json"))
        if judge.made_from != signal_state(args.pictures):
            sys.exit("the judge was trained with another version of the signals; run it on hr first")
        chances = [judge.chance(t.columns) for t in every]
        limits = read("hr", f"outcomes{tag}")["limits"]
    limits["judge"] = judge.limit
    result: dict = {"limits": limits, "right place from F1": RIGHT, "allowed wrong answers": WRONG_ANSWERS,
                    "languages": {}}
    for language, t, chance in zip(LANGUAGES, every, chances):
        entry = result["languages"][language] = evaluate(t, chance, lambda label, _: limits[label])
        np.savez(chances_file(args.name, language, args.pictures), chance=chance, limit=judge.limit,
                 made_from=t.made_from)
        print("==", language)
        for key, value in entry.items():
            if key != "methods":
                print("  ", key, value)
        for label, m in entry["methods"].items():
            e = m["ends"]
            print(f"   {label:38s} AUROC {[v[0] for v in m['AUROC'].values()]} limit {m['limit']}",
                  {k: v[0] for k, v in e["complete"].items()},
                  {k: e[k]["wrong place"][0] for k in SITUATIONS[1:]})
            print("     ", [[v if isinstance(v, float) else v[0] for v in line.values()]
                            for line in m["trade-off"]])
    every_top = [t.best(chance)[0] for t, chance in zip(every, chances)]
    result["both languages together"] = {
        f"wrongly answered, {s}": spread(np.concatenate([top[k] >= judge.limit for top in every_top]),
                                         np.concatenate([np.arange(t.count) for t in every]))
        for k, s in enumerate(SITUATIONS) if k}
    print("both languages together", result["both languages together"])
    human = np.array([q.by_people for q in load_questions(args.name)])
    result["questions by author"] = {
        author: {"questions": int(some.sum())} | {
            f"right place, {language}": spread((t.right[t.best(chance)[1][0]]
                                                & (t.best(chance)[0][0] >= judge.limit))[some])
            for language, t, chance in zip(LANGUAGES, every, chances)}
        for author, some in (("people", human), ("a language model", ~human)) if some.any()}
    print("questions by author", result["questions by author"])
    order = np.argsort(-np.abs(judge.weights))
    result["signals"] = len(judge.names)
    result["weights"] = {judge.names[i]: round(float(judge.weights[i]), 3) for i in order}
    print(list(result["weights"].items()))
    save(args.name, f"outcomes{tag}", result)


if __name__ == "__main__":
    main()
