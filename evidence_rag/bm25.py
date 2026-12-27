"""BM25 word search, written out so that every score can be explained word by word."""

import re
from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np
import Stemmer
from scipy.sparse import csc_matrix

WORD = re.compile(r"\b\w\w+\b")
STOPWORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the their then "
    "there these they this to was will with".split())
_stemmer = Stemmer.Stemmer("english")


def words(text: str) -> list[str]:
    """Lower-case word stems without very common words: 'The aircraft engines' -> aircraft, engin."""
    found = [w for w in WORD.findall(text.lower()) if w not in STOPWORDS]
    return _stemmer.stemWords(found)


class BM25:
    """The Lucene version of BM25.

    Score of a text = sum over the words of the question of (how rare is the word) x (how often does it
    occur in the text, with less and less effect, and less in long texts).
    """

    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75):
        bags = [Counter(words(t)) for t in texts]
        self.k1, self.b = k1, b
        self.length = np.array([sum(bag.values()) for bag in bags], float)
        self.column = {w: i for i, w in enumerate(sorted({w for bag in bags for w in bag}))}
        row = np.repeat(np.arange(len(bags)), [len(bag) for bag in bags])
        col = np.array([self.column[w] for bag in bags for w in bag], int)
        times = np.array([n for bag in bags for n in bag.values()], float)
        self.times = csc_matrix((times, (row, col)), shape=(len(bags), len(self.column)))
        self.visible = np.ones(len(bags), bool)
        self._count()

    def _count(self) -> None:
        self.count = int(self.visible.sum())
        self.mean = max(float(self.length[self.visible].mean()), 1e-9) if self.count else 1.0

    def without(self, hidden: np.ndarray) -> "BM25":
        """The same index as if the hidden texts had never been there: all statistics are counted again."""
        other = object.__new__(BM25)
        other.__dict__.update(self.__dict__)
        other.visible = ~np.asarray(hidden, bool)
        other._count()
        return other

    def _texts_with(self, word: str) -> tuple[np.ndarray, np.ndarray]:
        """Visible texts that contain a stem, and how often."""
        i = self.column.get(word)
        if i is None:
            return np.zeros(0, int), np.zeros(0)
        part = slice(self.times.indptr[i], self.times.indptr[i + 1])
        rows = self.times.indices[part]
        seen = self.visible[rows]
        return rows[seen], self.times.data[part][seen]

    def weight(self, word: str) -> float:
        """How rare a stem is; unknown stems get the weight of a word that occurs nowhere."""
        frequency = len(self._texts_with(word)[0])
        return float(np.log(1 + (self.count - frequency + 0.5) / (frequency + 0.5)))

    def known(self, question: str) -> float:
        """Share of the question whose words occur somewhere in the visible texts; rare words count more."""
        stems = set(words(question))
        weight = {word: self.weight(word) for word in stems}
        there = sum(weight[word] for word in stems if len(self._texts_with(word)[0]))
        return there / (sum(weight.values()) or 1.0)

    def scores(self, question: str, weight: Callable[[str], float] | None = None) -> np.ndarray:
        """One score per text, minus infinity for hidden texts.

        `weight` can bring in how rare a word is in another collection.
        """
        out = np.where(self.visible, 0.0, -np.inf)
        for word, repeated in Counter(words(question)).items():
            rows, times = self._texts_with(word)
            if len(rows):
                norm = self.k1 * (1 - self.b + self.b * self.length[rows] / self.mean)
                out[rows] += repeated * (weight or self.weight)(word) * times / (times + norm)
        return out
