"""Translates the German questions of a domain into English and keeps the result in the cache.

    python -m experiments.translate hr
"""

import argparse
import json
import sys
import time

from evidence_rag.data import Question, load_questions
from evidence_rag.pages import stamp
from evidence_rag.settings import CACHE, DATASETS, MODEL_FILES
from evidence_rag.translate import Translator

from .state import PACKAGE, begin


def questions_in(name: str, language: str, questions: list[Question]) -> list[str]:
    """Texts of all questions: en, de, or de_en (the German question translated by the small model)."""
    if language != "de_en":
        return [q.text[language] for q in questions]
    saved = json.loads((CACHE / name / "questions_de_en.json").read_text(encoding="utf-8"))
    if not isinstance(saved, dict) or saved["made_from"] != made_from(questions):
        sys.exit(f"the translations are older than the code or the questions: experiments.translate {name}")
    return saved["texts"]


def made_from(questions: list[Question]) -> str:
    """Checksum of the code, the model and the German questions behind the translations."""
    return stamp((PACKAGE / "translate.py").read_text(encoding="utf-8"), MODEL_FILES["translate"],
                 [q.text["de"] for q in questions])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=DATASETS)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    begin(args.name)
    questions = load_questions(args.name)
    model, start = Translator(threads=args.threads), time.time()
    made = model.translate([q.text["de"] for q in questions])
    print(f"{len(made)} questions in {time.time() - start:.0f} s")
    path = CACHE / args.name / "questions_de_en.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"made_from": made_from(questions), "texts": made}, ensure_ascii=False,
                               indent=1), encoding="utf-8")
    for q, text in list(zip(questions, made))[:8]:
        print(f"\nde    {q.text['de']}\nde_en {text}\nen    {q.text['en']}")


if __name__ == "__main__":
    main()
