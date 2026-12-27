"""Late interaction (ColBERT): one small vector per word piece instead of one per text.

A page is scored word by word: every word of the question looks for its best match on the page, and
the best matches are added up. The same matches later show WHERE on the page the question fits.
"""

import json
import string
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .settings import MODEL_FILES, MODELS


@dataclass
class Tokens:
    """Vectors of one text and where each of them comes from."""

    vectors: np.ndarray                       # (tokens, dimensions), length 1 each
    spans: np.ndarray                         # (tokens, 2), first and last character in the text


def lower(text: str) -> str:
    """Lower case that never changes the length, so that positions in the text stay valid."""
    small = text.lower()
    if len(small) == len(text):
        return small
    return "".join(c.lower() if len(c.lower()) == 1 else c for c in text)


class TextModel:
    """mxbai-edge-colbert: a 32-million-parameter encoder with three linear layers on top."""

    def __init__(self, folder: Path | None = None, threads: int | None = None):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        if threads:
            torch.set_num_threads(threads)
        folder = folder or MODELS / MODEL_FILES["colbert"].folder
        config = json.loads((folder / "config_sentence_transformers.json").read_text("utf-8"))
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        self.model = AutoModel.from_pretrained(folder, dtype=torch.float32).eval()
        layers = [load_file(folder / f"{i}_Dense" / "model.safetensors") for i in (1, 2, 3)]
        self.projection = layers[0]["linear.weight"]
        for layer in layers[1:]:                                   # three linear layers are one matrix
            self.projection = layer["linear.weight"] @ self.projection
        self.lengths = {"query": config["query_length"], "document": config["document_length"]}
        self.start = {"query": self.tokenizer.convert_tokens_to_ids("[Q] "),
                      "document": self.tokenizer.convert_tokens_to_ids("[D] ")}
        self.skip = set(self.tokenizer.convert_tokens_to_ids(list(string.punctuation)))

    def encode(self, texts: Sequence[str], kind: str, longest: int | None = None,
               batch: int = 8) -> list[Tokens]:
        """Vectors of questions (`kind` = query) or pages (document); long texts are cut."""
        longest = longest or self.lengths[kind]
        coded = [self.tokenizer(lower(t), truncation=True, max_length=longest - 1,
                                return_offsets_mapping=True) for t in texts]
        order = sorted(range(len(texts)), key=lambda i: len(coded[i]["input_ids"]))
        out: list[Tokens | None] = [None] * len(texts)
        for at in range(0, len(order), batch):
            part = order[at:at + batch]
            width = max(len(coded[i]["input_ids"]) for i in part) + 1
            ids = np.full((len(part), width), self.tokenizer.pad_token_id)
            for row, i in enumerate(part):                         # [CLS] [Q] word pieces [SEP]
                piece = coded[i]["input_ids"]
                ids[row, :len(piece) + 1] = [piece[0], self.start[kind], *piece[1:]]
            mask = ids != self.tokenizer.pad_token_id
            with self.torch.inference_mode():
                hidden = self.model(input_ids=self.torch.from_numpy(ids),
                                    attention_mask=self.torch.from_numpy(mask).long()
                                    ).last_hidden_state
                vectors = hidden @ self.projection.T
                vectors = self.torch.nn.functional.normalize(vectors, dim=-1).numpy()
            for row, i in enumerate(part):
                spans = np.array([(0, 0), (0, 0), *coded[i]["offset_mapping"][1:]])
                keep = mask[row].copy()
                if kind == "document":                             # punctuation matches everything
                    keep &= ~np.isin(ids[row], list(self.skip))
                out[i] = Tokens(vectors[row][keep], spans[keep[:len(spans)]])
        return out


class TokenIndex:
    """All token vectors of a collection in one array, with the start of every page."""

    def __init__(self, vectors: np.ndarray, starts: np.ndarray, spans: np.ndarray):
        self.vectors, self.starts, self.spans = vectors, np.asarray(starts), spans

    @classmethod
    def build(cls, tokens: Sequence[Tokens]) -> "TokenIndex":
        starts = np.concatenate([[0], np.cumsum([len(t.vectors) for t in tokens])])
        return cls(np.concatenate([t.vectors for t in tokens]).astype(np.float16), starts,
                   np.concatenate([t.spans for t in tokens]).astype(np.int32))

    @classmethod
    def load(cls, folder: Path) -> "TokenIndex":
        """Opens a finished index; the vectors stay on the disk and are read when needed."""
        return cls(np.load(folder / "vectors.npy", mmap_mode="r"), np.load(folder / "starts.npy"),
                   np.load(folder / "spans.npy", mmap_mode="r"))

    @classmethod
    def create(cls, folder: Path, items: Sequence, encode: Callable[[list], list[Tokens]],
               step: int = 100, pause: Callable[[], None] | None = None) -> "TokenIndex":
        """Encodes a collection (texts or pictures of pages).

        Every `step` pages are saved, so an interrupted run can continue. `pause` is called before
        each part and may end the program.
        """
        if (folder / "starts.npy").exists():
            return cls.load(folder)
        folder.mkdir(parents=True, exist_ok=True)
        parts, begin, fresh = [], time.time(), 0
        for first in range(0, len(items), step):
            part = folder / f"part_{first:06d}.npz"
            parts.append(part)
            if not part.exists():
                if pause:
                    pause()
                small = cls.build(encode(list(items[first:first + step])))
                draft = part.with_suffix(".tmp.npz")
                np.savez(draft, vectors=small.vectors, starts=small.starts, spans=small.spans)
                draft.replace(part)
                fresh += min(step, len(items) - first)
                print(f"  {min(first + step, len(items))} of {len(items)} pages, "
                      f"{(time.time() - begin) / fresh:.2f} s per page", flush=True)
        small = [np.load(part) for part in parts]
        ends = np.cumsum([0] + [s["starts"][-1] for s in small])
        size = small[0]["vectors"].shape[1]
        whole = np.lib.format.open_memmap(folder / "vectors.npy", "w+", np.float16, (int(ends[-1]), size))
        for at, s in zip(ends, small):
            whole[at:at + s["starts"][-1]] = s["vectors"]
        whole.flush()
        np.save(folder / "spans.npy", np.concatenate([s["spans"] for s in small]))
        np.save(folder / "starts.npy",
                np.concatenate([[0], *(s["starts"][1:] + at for at, s in zip(ends, small))]))
        for part, s in zip(parts, small):
            s.close()
            part.unlink()
        return cls.load(folder)

    def page(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Vectors and text positions of one page."""
        part = slice(self.starts[i], self.starts[i + 1])
        return np.asarray(self.vectors[part], np.float32), np.asarray(self.spans[part])

    def scores(self, questions: Sequence[np.ndarray], block: int = 8000) -> np.ndarray:
        """MaxSim: for every page the sum over the question words of their best match on the page.

        Returns a table questions x pages. A few pages are read at a time, so little memory is used.
        """
        words = np.concatenate(questions).T
        first_word = np.concatenate([[0], np.cumsum([len(q) for q in questions])[:-1]])
        pages = len(self.starts) - 1
        total = np.zeros((len(questions), pages), np.float32)
        first = 0
        while first < pages:
            last = int(np.searchsorted(self.starts, self.starts[first] + block, side="right")) - 1
            last = min(max(first + 1, last), pages)
            cuts = self.starts[first:last + 1] - self.starts[first]
            match = np.asarray(self.vectors[self.starts[first]:self.starts[last]], np.float32) @ words
            for page, (begin, end) in enumerate(zip(cuts, cuts[1:]), first):
                if end > begin:                            # .max() here is 25 times faster than reduceat
                    total[:, page] = np.add.reduceat(match[begin:end].max(axis=0), first_word)
            first = last
        return total


def best_matches(question: np.ndarray, page: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every question word the position of its best match on the page and the similarity."""
    match = question @ page.T
    where = match.argmax(axis=1)
    return where, match[np.arange(len(where)), where]
