"""Shared helpers of the experiments: score tables, kinds of evidence and result files."""

import json
import sys
from collections.abc import Iterable, Sequence
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

from evidence_rag.build import index_folder, open_images, text_index
from evidence_rag.data import Label, Question, load_pages, load_questions
from evidence_rag.evidence import Asked, Finder, PagePictures
from evidence_rag.late import TextModel
from evidence_rag.metrics import interval
from evidence_rag.pages import layouts, stamp
from evidence_rag.settings import CACHE, EDGE, RESULTS
from evidence_rag.signals import UnitIndex

from .state import PACKAGE, origin
from .translate import questions_in

RIGHT = 0.35           # a box is at the right place from this F1 on; four of five pairs of people reach it
KINDS = {"text only": None, "table": {"Table"}, "chart": {"Chart"}, "picture": {"Infographic", "Image"}}
METHOD_CODE = {"bm25": ("bm25.py",), "e5": ("dense.py",), "colbert": ("late.py",),
               "vision": ("vision.py", "late.py")}


def asked_questions(name: str, language: str, questions: list[Question],
                    pictures: bool = False) -> list[Asked]:
    """All questions of a domain in one language with their vectors."""
    english = questions_in(name, language, questions)
    original = [q.text[language.partition("_")[0]] for q in questions]
    vectors = [q.vectors for q in TextModel(threads=2).encode(english, "query")]
    images: list[np.ndarray | None] = [None] * len(questions)
    if pictures:
        from evidence_rag.vision import PageReader
        images = [q.vectors for q in PageReader(device="CPU").read_questions(english)]
    return [Asked(*one) for one in zip(original, english, vectors, images)]


def finder(name: str, pictures: bool = False, edge: int = EDGE) -> Finder:
    """Everything that is needed to look for evidence on the pages of a domain."""
    pages = load_pages(name)
    found = layouts(name, pages)
    sizes = [(p.width, p.height) for p in found]
    seen = PagePictures(open_images(name, pages, edge), sizes, edge) if pictures else None
    return Finder(UnitIndex(found), text_index(name, pages), pictures=seen)


def score_file(name: str, system: str, language: str) -> Path:
    return CACHE / name / "scores" / f"{system}.{language}.npy"


@lru_cache(maxsize=64)
def table_state(name: str, system: str, language: str) -> str:
    """Checksum of everything behind a score table: code of the method, pages and questions."""
    code = next(files for method, files in METHOD_CODE.items() if system.startswith(method))
    note = index_folder(name, system) / "made_from.json" if system != "bm25" else CACHE / name / "layout.txt"
    return stamp([(PACKAGE / file).read_text(encoding="utf-8") for file in code],
                 note.read_text(encoding="utf-8") if note.exists() else "pages of the data set",
                 questions_in(name, language, load_questions(name)))


def table(name: str, system: str, language: str) -> np.ndarray:
    """Scores of one search method: questions x pages (written by experiments.scores)."""
    path = score_file(name, system, language)
    note = path.with_suffix(".txt")
    if not note.exists() or note.read_text(encoding="utf-8") != table_state(name, system, language):
        sys.exit(f"{path.name} is older than its code, pages or questions; run experiments.scores again")
    return np.load(path)


def has_kind(label: Label, kind: str) -> bool:
    """Is the evidence on this page (also) of this kind?"""
    wanted = KINDS[kind]
    return set(label.kinds) == {"Text"} if wanted is None else bool(wanted & set(label.kinds))


def question_has_kind(question: Question, kind: str) -> bool:
    """Text only: all pages of the question; other kinds: at least one page."""
    test = all if KINDS[kind] is None else any
    return test(has_kind(label, kind) for label in question.labels.values())


def spread(values: Iterable[float], questions: Sequence[int] | None = None) -> list[float]:
    """Mean over questions and 95 % interval, rounded for the result files."""
    return [round(v, 4) for v in interval(list(values), questions)]


def save(name: str, part: str, data: dict) -> Path:
    """Writes results/<name>_<part>.json; the tables of the README are filled from these files."""
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}_{part}.json"
    data = {"data": name, "made": datetime.now().isoformat(timespec="minutes"), **data} | origin(name, path)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {path}")
    return path


def read(name: str, part: str) -> dict:
    return json.loads((RESULTS / f"{name}_{part}.json").read_text(encoding="utf-8"))
