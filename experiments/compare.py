"""Text alone against text and pictures, question by question; on the EU reports also the four decisions.

    python -m experiments.compare hr

I wrote four rules down before their numbers existed. This program applies them to the result files, so
that no decision depends on how a number feels afterwards:

1. The picture of a page may take part in the search if reading it at 1,024 instead of 2,048 pixels costs
   the image model at most 2 points NDCG@10. (2,048 pixels are too slow for all pages of the manuals.)
2. Even then it only takes part if it brings at least one more right place per 100 questions.
3. The language model gets the prompt that brings more proven sentences when everything is there, minus
   those that it still brings when the topic is missing. Equal within one point: the one that may refuse.
4. Short answers are shown if at least 40 % of the replies keep a proven sentence, and if the checks
   accept at most 20 % of the sentences with a wrong source.
"""

import argparse
import sys

import numpy as np

from evidence_rag.settings import DATASETS

from .common import read, save, spread
from .outcomes import LANGUAGES, Trials, chances_file
from .state import begin
from .trials import load_trials

LOSS, GAIN, KEPT, PASSED = 0.02, 0.01, 0.40, 0.20
SIZES = "page image, 2048 pixels (en) minus page image, 1024 pixels (en)"
PROMPTS = {"may say not found": "", "must answer": "_always"}


def right_places(name: str, language: str, pictures: bool) -> np.ndarray:
    """For every question: did the system answer, and did it point to the right place?"""
    t = Trials(load_trials(name, language, pictures))
    saved = np.load(chances_file(name, language, pictures))
    if str(saved["made_from"]) != t.made_from:
        sys.exit("the judge has not seen the present trials yet; run experiments.outcomes again")
    top, row = t.best(saved["chance"])
    return ((top[0] >= saved["limit"]) & t.right[row[0]]).astype(float)


def decide(loss: list[float], gain: list[float], answers: dict[str, dict[str, dict]],
           support: dict) -> dict:
    """The four decisions. `answers` holds the results of both prompts, for each language."""
    wins = {}
    for prompt, languages in answers.items():
        proven = [r["questions with a proven sentence"] for r in languages.values()]
        wins[prompt] = round(float(np.mean([p["complete"][0] - p["topic missing"][0] for p in proven])), 4)
    refusing, forced = PROMPTS
    prompt = forced if wins[forced] > wins[refusing] + 0.01 else refusing
    english = answers[prompt]["en"]
    replies = english["checks"]["complete"]["questions"]
    kept = round(english["questions with a proven sentence"]["complete"][0] * english["questions"])
    wrong = support["both checks, wrong source"]
    searches = loss[0] <= LOSS
    return {
        "1 page size": {"loss with 1,024 pixels": loss, "allowed": LOSS, "picture may search": searches},
        "2 system": {"gain by the picture": gain, "needed": GAIN, "gain is large enough": gain[0] >= GAIN,
                     "final system": "text and pictures" if searches and gain[0] >= GAIN else "text"},
        "3 prompt": {"difference": wins, "chosen": prompt},
        "4 short answers": {"replies": replies, "with a proven sentence": kept,
                            "share": round(kept / replies, 4), "needed": KEPT,
                            "wrong sources accepted": wrong, "allowed": PASSED,
                            "shown": kept / replies >= KEPT and wrong[0] <= PASSED}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=DATASETS)
    name = parser.parse_args().name
    begin(name)
    good = {pictures: {language: right_places(name, language, pictures) for language in LANGUAGES}
            for pictures in (False, True)}
    for by_language in good.values():
        by_language["both"] = np.mean([by_language[language] for language in LANGUAGES], axis=0)
    out: dict = {"right places": {
        language: {"text": spread(good[False][language]), "text and pictures": spread(good[True][language]),
                   "difference": spread(good[True][language] - good[False][language])}
        for language in good[True]}}
    if name == "hr":
        answers = {prompt: {language: read(name, f"answers_{language}{tag}") for language in LANGUAGES}
                   for prompt, tag in PROMPTS.items()}
        out["decisions"] = decide(read(name, "retrieval")["differences"][SIZES],
                                  out["right places"]["both"]["difference"], answers, read(name, "support"))
    for part in out.values():
        for key, value in part.items():
            print(key, value)
    save(name, "compare", out)


if __name__ == "__main__":
    main()
