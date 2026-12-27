"""From a question to a marked page: translate, search, judge, mark, answer, check."""

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .answer import Writer
from .boxes import BoxScorer
from .check import SupportModel, check
from .dense import SentenceModel
from .evidence import Asked, Found
from .language import language_of
from .late import TextModel
from .refuse import Judge
from .search import Library, document_titles, examine
from .translate import Translator

TRAINED = Path(__file__).parent / "trained"
PLACES = 3                                     # pages that are shown
PIECES = 4                                     # marked places that the answer model may read
SUPPORT = 0.5                                  # from this value on the support model agrees


@dataclass
class Place:
    """One page of the result."""

    page: int                                  # number in the library
    chance: float                              # that people would mark this page for this question
    found: Found


@dataclass
class Reply:
    """Everything the system knows about one question."""

    question: str
    language: str
    english: str
    limit: float
    places: list[Place]                        # best first; also filled if the reply is "not found"
    sentences: list[dict] = field(default_factory=list)
    pieces: list[tuple[int, int]] = field(default_factory=list)    # number of the place, of the mark
    raw_answer: str | None = None
    refused: bool = False                      # the answer model itself found no answer in the text
    trouble: str | None = None                 # the answer model could not be used
    seconds: dict[str, float] = field(default_factory=dict)

    @property
    def confidence(self) -> float:
        return self.places[0].chance if self.places else 0.0

    @property
    def found(self) -> bool:
        return self.confidence >= self.limit


def readable_pieces(places: Sequence[Place], limit: float, most: int = PIECES) -> list[tuple[int, int]]:
    """The marked places for the answer model: from the best page, then from other pages above the limit."""
    out = [(k, m) for k, place in enumerate(places) if k == 0 or place.chance >= limit
           for m in range(len(place.found.marks))]
    return out[:most]


class Assistant:
    """Loads the models once and answers questions about one or several libraries."""

    def __init__(self, names: Sequence[str], edge: int | None = None, answers: bool = True, threads: int = 4,
                 may_refuse: bool = True):
        kind = "_pictures" if edge else ""
        self.judge = Judge.load(TRAINED / f"judge{kind}.json")
        scorer = BoxScorer.load(TRAINED / f"box_scorer{kind}.json")
        self.libraries = {name: Library(name, scorer, edge) for name in names}
        self.titles = {name: document_titles(sorted({p.doc for p in library.pages}))
                       for name, library in self.libraries.items()}
        self.text, self.sentences = TextModel(threads=threads), SentenceModel(threads=threads)
        self.translator = Translator(threads=threads)
        self.reader, self.may_refuse = None, may_refuse           # may the language model say NOT FOUND?
        if edge:
            from .vision import PageReader
            self.reader = PageReader(device="CPU")
        self.support = SupportModel(threads=threads) if answers else None
        self.writer = Writer(threads=threads).__enter__() if answers else None     # last: it is a program

    def close(self) -> None:
        if self.writer:
            self.writer.__exit__(None, None, None)
            self.writer = None

    def understand(self, question: str, language: str | None = None) -> tuple[str, Asked, np.ndarray]:
        """Language (guessed if it is not given), English text and all vectors of a question."""
        language = language or language_of(question)
        english = self.translator.translate([question])[0] if language == "de" else question
        image = self.reader.read_questions([english])[0].vectors if self.reader else None
        asked = Asked(question, english, self.text.encode([english], "query")[0].vectors, image)
        return language, asked, self.sentences.encode([english], "query")[0]

    def ask(self, question: str, name: str, answer: bool = True, hidden: np.ndarray | None = None,
            language: str | None = None) -> Reply:
        """Searches one library; writes an answer only if the evidence is good enough."""
        clock, seconds = time.perf_counter(), {}

        def lap(step: str) -> None:
            nonlocal clock
            seconds[step], clock = time.perf_counter() - clock, time.perf_counter()
        library = self.libraries[name]
        language, asked, sentence = self.understand(question, language)
        lap("read the question")
        raw, seen = library.scores(asked, sentence, hidden)
        lap("search")
        chosen, signals, found = examine(asked, raw, seen, library.find, library.where)
        chance = self.judge.chance(signals) if len(chosen) else np.zeros(0)
        order = np.argsort(-chance, kind="stable")
        places = [Place(int(chosen[i]), float(chance[i]), found[i]) for i in order[:PLACES]]
        reply = Reply(question, language, asked.english, self.judge.limit, places, seconds=seconds)
        lap("judge and mark")
        if answer and self.writer and reply.found:
            self.write(reply, library)
            lap("write and check")
        return reply

    def write(self, reply: Reply, library: Library) -> None:
        """Lets the language model write from the marked places and checks every sentence."""
        reply.pieces = readable_pieces(reply.places, reply.limit)
        texts = [library.find.text(reply.places[k].page, reply.places[k].found.marks[m])
                 for k, m in reply.pieces]
        if not texts:                                              # a page without any text or figure
            reply.refused = True
            return
        try:
            written = self.writer.ask(reply.question, texts, reply.language, may_refuse=self.may_refuse)
        except (OSError, RuntimeError) as error:                   # page and box are still worth showing
            reply.trouble = f"The language model did not answer ({type(error).__name__})."
            return
        reply.raw_answer, reply.refused = written.raw, not written.found
        for sentence in written.sentences:
            verdict = check(sentence, texts, self.support)
            reply.sentences.append({
                "text": sentence.text, "cites": sentence.cites, "numbers": verdict.numbers,
                "support": verdict.support,
                "proven": verdict.cited and verdict.numbers and (verdict.support or 0) >= SUPPORT})
