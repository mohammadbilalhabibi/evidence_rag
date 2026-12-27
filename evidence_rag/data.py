"""Pages, questions and human labels of one domain.

A question exists in six languages. All versions share one `group` number, so that they stay
together in every split and in every bootstrap sample.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow.parquet as pq

from .settings import DATA

LANGUAGES = {"english": "en", "french": "fr", "spanish": "es", "italian": "it", "german": "de",
             "portuguese": "pt"}
Box = tuple[float, float, float, float]        # x0, y0, x1, y1 with the origin at the top left


@dataclass
class Page:
    """One page of one document. `text` is the page text that comes with the data set."""

    pid: int
    doc: str
    number: int            # counts from 0
    text: str


@dataclass
class Label:
    """What people marked on one page for one question."""

    relevance: int                                                      # 1 = part, 2 = complete answer
    kinds: list[str]                                                    # Text, Table, Chart, ...
    zones: dict[int, list[Box]] = field(default_factory=dict)           # annotator -> boxes (200 dpi)


@dataclass
class Question:
    """One question with its texts in all languages, its reference answer and its labels."""

    group: int
    text: dict[str, str]                     # language code -> question
    ids: dict[str, int]
    types: list[str]
    form: str
    kinds: list[str]
    answer: str
    raw_answers: list[str]
    labels: dict[int, Label] = field(default_factory=dict)              # page id -> label
    by_people: bool = True                   # otherwise a language model wrote the question


def own_pages(folder: Path) -> list[Page]:
    """Pages of your own PDFs: every file in the folder is one document."""
    import pypdfium2 as pdfium
    pages: list[Page] = []
    for file in sorted(folder.glob("*.pdf")):
        pdf = pdfium.PdfDocument(file)
        pages += [Page(len(pages) + i, file.stem, i, "") for i in range(len(pdf))]
        pdf.close()
    return pages


def load_pages(name: str, root: Path = DATA) -> list[Page]:
    """All pages of a domain in the order of the data set, or of your own PDFs in <name>/pdfs."""
    pages = []
    for file in sorted((root / name).glob("corpus_*.parquet")):
        for r in pq.read_table(file).to_pylist():
            pages.append(Page(int(r["corpus_id"]), r["doc_id"], int(r["page_number_in_doc"]),
                              r["markdown"] or ""))
    pages = pages or own_pages(root / name / "pdfs")
    if not pages:
        raise FileNotFoundError(f"no documents in {root / name}; run python -m evidence_rag.download "
                                f"or put your own PDFs into {root / name / 'pdfs'}")
    return pages


def load_questions(name: str, root: Path = DATA) -> list[Question]:
    """All questions with their human labels; the six language versions become one object."""
    per_language = defaultdict(list)
    for r in pq.read_table(root / name / "queries.parquet").to_pylist():
        per_language[LANGUAGES[r["language"]]].append(r)
    english = per_language["en"]
    questions = []
    for i, r in enumerate(english):
        versions = {code: rows[i] for code, rows in per_language.items()}
        if any(v["raw_answers"] != r["raw_answers"] for v in versions.values()):
            raise ValueError(f"the language versions of question {i} do not belong together")
        questions.append(Question(
            group=i,
            text={code: v["query"].strip() for code, v in versions.items()},
            ids={code: int(v["query_id"]) for code, v in versions.items()},
            types=list(r["query_types"] or []), form=r["query_format"] or "",
            kinds=list(r["content_type"] or []), answer=r["answer"] or "",
            raw_answers=list(r["raw_answers"] or []), by_people=r["query_generator"] == "human"))
    by_id = {q.ids["en"]: q for q in questions}
    for r in pq.read_table(root / name / "qrels.parquet").to_pylist():
        question = by_id.get(int(r["query_id"]))
        if question is None or int(r["score"]) <= 0:
            continue
        zones = defaultdict(list)
        for b in r["bounding_boxes"] or []:
            x0, x1 = sorted((float(b["x1"]), float(b["x2"])))
            y0, y1 = sorted((float(b["y1"]), float(b["y2"])))
            if x1 > x0 and y1 > y0:
                zones[int(b["annotator"])].append((x0, y0, x1, y1))
        question.labels[int(r["corpus_id"])] = Label(int(r["score"]), list(r["content_type"] or []),
                                                     dict(zones))
    return questions
