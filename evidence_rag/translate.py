"""Translates German questions into English (opus-mt-de-en, runs on the processor)."""

from collections.abc import Sequence
from pathlib import Path

from .settings import MODEL_FILES, MODELS


class Translator:
    """A small translation network (75 million parameters) made for one direction: German to English."""

    def __init__(self, folder: Path | None = None, threads: int | None = None):
        import torch
        from transformers import MarianMTModel, MarianTokenizer

        self.torch = torch
        if threads:
            torch.set_num_threads(threads)
        folder = folder or MODELS / MODEL_FILES["translate"].folder
        self.tokenizer = MarianTokenizer.from_pretrained(folder)
        self.model = MarianMTModel.from_pretrained(folder, weights_only=True).eval()
        self.model.generation_config.max_length = None             # the limit is given in translate()

    def translate(self, texts: Sequence[str], batch: int = 8, beams: int = 4) -> list[str]:
        out: list[str] = []
        for at in range(0, len(texts), batch):
            coded = self.tokenizer(list(texts[at:at + batch]), return_tensors="pt", padding=True,
                                   truncation=True, max_length=256)
            with self.torch.inference_mode():
                made = self.model.generate(**coded, num_beams=beams, max_new_tokens=200)
            out += self.tokenizer.batch_decode(made, skip_special_tokens=True)
        return out
