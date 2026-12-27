"""One vector per text (multilingual-e5-small). Texts with a similar meaning get similar vectors,
also across languages: a German question lies close to the English passage that answers it.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .settings import MODEL_FILES, MODELS


class SentenceModel:
    """Reads up to 512 word pieces and returns the mean of the word vectors, length 1."""

    def __init__(self, folder: Path | None = None, threads: int | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        if threads:
            torch.set_num_threads(threads)
        folder = folder or MODELS / MODEL_FILES["e5"].folder
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        self.model = AutoModel.from_pretrained(folder, dtype=torch.float32).eval()

    def encode(self, texts: Sequence[str], kind: str, longest: int = 512, batch: int = 32) -> np.ndarray:
        """`kind` is query or passage; the model was trained with these words in front of every text."""
        coded = [self.tokenizer(f"{kind}: {t}", truncation=True, max_length=longest)["input_ids"]
                 for t in texts]
        order = sorted(range(len(texts)), key=lambda i: len(coded[i]))      # little padding, less work
        out = np.zeros((len(texts), self.model.config.hidden_size), np.float32)
        for at in range(0, len(order), batch):
            part = order[at:at + batch]
            width = max(len(coded[i]) for i in part)
            ids = np.full((len(part), width), self.tokenizer.pad_token_id)
            for row, i in enumerate(part):
                ids[row, :len(coded[i])] = coded[i]
            mask = self.torch.from_numpy(ids != self.tokenizer.pad_token_id)
            with self.torch.inference_mode():
                hidden = self.model(input_ids=self.torch.from_numpy(ids),
                                    attention_mask=mask.long()).last_hidden_state
                mean = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
                out[part] = self.torch.nn.functional.normalize(mean, dim=-1).numpy()
        return out


def cut_text(text: str, longest: int = 1000) -> list[str]:
    """Cuts a long text at the ends of its lines (table rows), otherwise between two words."""
    out = []
    while len(text) > longest:
        at = max(text.rfind("\n", 1, longest + 1), 0) or max(text.rfind(" ", 1, longest + 1), 0) or longest
        out.append(text[:at].rstrip())
        text = text[at:].lstrip()
    return [part for part in (*out, text) if part]


def passages(blocks: Sequence[str], longest: int = 1000) -> list[str]:
    """Joins the blocks of a page in reading order to passages of up to `longest` characters.

    A longer block, mostly a table, is cut: the model does not read more than 512 word pieces.
    """
    out: list[str] = []
    for text in (part for block in blocks for part in cut_text(block, longest)):
        if out and len(out[-1]) + len(text) < longest:
            out[-1] += "\n" + text
        else:
            out.append(text)
    return out


def best_per_page(similarity: np.ndarray, page_of: np.ndarray, pages: int) -> np.ndarray:
    """Score of a page = score of its best passage. `similarity` is questions x passages."""
    out = np.full((len(similarity), pages), -1.0, np.float32)
    for column, page in enumerate(page_of):
        np.maximum(out[:, page], similarity[:, column], out=out[:, page])
    return out
