"""Questions without an answer: the proof is hidden from the search, on two levels.

topic missing    all documents with a labelled page are hidden, and also their families: other editions
                 of the same report and documents that repeat a part of the text
proof missing    only the labelled pages and the pages directly before and after them are hidden; the
                 rest of the document stays, so the topic is still there

The second level is harder and closer to real life. Its limit: people did not label every page, so an
unlabelled page can still contain (a part of) the answer.
"""

import re
from collections import Counter, defaultdict

import numpy as np

from evidence_rag.data import Page, Question

LEVELS = ("topic missing", "proof missing")
SHARED = 0.10          # documents belong together if they share this part of their 8-word sequences
STANDARD = 3           # sequences in more documents are standard text (safety notes, forms) and do not count


def title(doc: str) -> str:
    """Name of a document without publication code, year, checklist and part number."""
    doc = re.sub(r"-[A-Z]{2,4}\d{7}[A-Z]{3}$|-KEBD?N?\d{5}ENN$", "", doc)
    return re.sub(r"CL-\d+$|_\d{1,4}$", "", doc)


def families(pages: list[Page], texts: list[str]) -> dict[str, int]:
    """Number of the family of every document."""
    sequences: dict[str, set[int]] = defaultdict(set)
    for page, text in zip(pages, texts):
        w = re.findall(r"\w+", text.lower())
        sequences[page.doc] |= {hash(tuple(w[i:i + 8])) for i in range(len(w) - 7)}
    docs = list(sequences)
    documents = Counter(s for found in sequences.values() for s in found)
    sequences = {doc: {s for s in found if documents[s] <= STANDARD} for doc, found in sequences.items()}
    family = {doc: i for i, doc in enumerate(docs)}
    for i, a in enumerate(docs):
        for b in docs[:i]:
            smaller = min(len(sequences[a]), len(sequences[b]))
            shared = len(sequences[a] & sequences[b]) / smaller if smaller else 0.0
            if title(a) == title(b) or shared >= SHARED:
                old, new = family[a], family[b]
                family = {doc: new if number == old else number for doc, number in family.items()}
    return family


def topic_mask(question: Question, pages: list[Page], family: dict[str, int]) -> np.ndarray:
    """True for every page of the documents that contain a labelled page, and of their families."""
    answers = {family[p.doc] for p in pages if p.pid in question.labels}
    return np.array([family[p.doc] in answers for p in pages])


def proof_mask(question: Question, pages: list[Page]) -> np.ndarray:
    """True for the labelled pages and their direct neighbours in the same document."""
    marked = {(p.doc, p.number) for p in pages if p.pid in question.labels}
    return np.array([any((p.doc, p.number + step) in marked for step in (-1, 0, 1)) for p in pages])


def hidden_pages(level: str, question: Question, pages: list[Page], family: dict[str, int]) -> np.ndarray:
    return topic_mask(question, pages, family) if level == LEVELS[0] else proof_mask(question, pages)
