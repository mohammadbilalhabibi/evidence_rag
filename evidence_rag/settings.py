"""Paths, data sets and models in one place.

Everything large (documents, model weights, caches) lives in one data folder. Set the environment
variable EVIDENCE_DATA to put it on another drive; the default is the folder data of this project.
"""

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("EVIDENCE_DATA", PROJECT / "data"))
MODELS = DATA / "models"
CACHE = DATA / "cache"
RESULTS = PROJECT / "results"

LABEL_DPI = 200        # the human boxes are given in pixels of the page rendered at 200 dpi
SEED = 0


@dataclass(frozen=True)
class Dataset:
    """One domain of the ViDoRe v3 benchmark on Hugging Face, pinned to a revision."""

    name: str
    repo: str
    revision: str
    corpus_files: int
    title: str


DATASETS = {
    "hr": Dataset("hr", "vidore/vidore_v3_hr", "0cdf0979f2c5a0fd3e335e6373b9da48a9fe3bc3", 1,
                  "EU reports on work and employment"),
    "industrial": Dataset("industrial", "vidore/vidore_v3_industrial",
                          "e26c864724f5dd71a3d7d739272d95637764cee9", 5,
                          "aircraft maintenance manuals"),
}


@dataclass(frozen=True)
class Model:
    """A model repository on Hugging Face, pinned to a revision, with the files that are needed."""

    folder: str
    repo: str
    revision: str
    files: tuple[str, ...]


EDGE = 1024                                    # long side of the page images in the final system, in pixels

MODEL_FILES = {
    "e5": Model("multilingual-e5-small", "intfloat/multilingual-e5-small",
                "614241f622f53c4eeff9890bdc4f31cfecc418b3",
                ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "sentencepiece.bpe.model")),
    "colbert": Model("mxbai-edge-colbert", "mixedbread-ai/mxbai-edge-colbert-v0-32m",
                     "bb13a29ec9b1e7edd4ba8f7a0776c48b55cbad66",
                     ("config.json", "config_sentence_transformers.json", "modules.json",
                      "sentence_bert_config.json", "special_tokens_map.json", "tokenizer.json",
                      "tokenizer_config.json", "model.safetensors",
                      "1_Dense/config.json", "1_Dense/model.safetensors",
                      "2_Dense/config.json", "2_Dense/model.safetensors",
                      "3_Dense/config.json", "3_Dense/model.safetensors")),
    "vision": Model("colmodernvbert", "ModernVBERT/colmodernvbert-merged",
                    "a8b921f15ec3c8ba4264d40e1dbd7d77ea1336f0",
                    ("config.json", "config_sentence_transformers.json", "modules.json",
                     "sentence_bert_config.json", "preprocessor_config.json",
                     "processor_config.json", "special_tokens_map.json", "tokenizer.json",
                     "tokenizer_config.json", "chat_template.jinja",
                     "additional_chat_templates/sentence_transformers.jinja",
                     "model.safetensors", "1_Dense/config.json", "1_Dense/model.safetensors",
                     "2_Normalize/config.json", "3_MultiVectorMask/config.json")),
    "translate": Model("opus-mt-de-en", "Helsinki-NLP/opus-mt-de-en",
                       "1a922f3b32a8e809e17a47d4b32142d8105924e5",
                       ("config.json", "generation_config.json", "pytorch_model.bin", "source.spm",
                        "target.spm", "tokenizer_config.json", "vocab.json")),
    "answer": Model("qwen3.5-0.8b", "unsloth/Qwen3.5-0.8B-GGUF",
                    "6ab461498e2023f6e3c1baea90a8f0fe38ab64d0", ("Qwen3.5-0.8B-Q4_K_M.gguf",)),
    "support": Model("mdeberta-xnli", "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
                     "b5113eb38ab63efdd7f280f8c144ea8b13f978ce",
                     ("config.json", "tokenizer.json", "tokenizer_config.json",
                      "special_tokens_map.json", "model.safetensors")),
}
