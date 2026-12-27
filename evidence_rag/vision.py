"""Reads a page as a picture (ColModernVBERT, an image and text network with 250 million parameters).

The page is cut into tiles of 512 x 512 pixels. Every tile becomes 8 x 8 vectors, and every vector
belongs to a known place on the page. A question can therefore be compared with places and not only
with whole pages: the result is a heat map.

The network runs with OpenVINO, on the integrated graphics of the laptop if there is one.
"""

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .late import Tokens
from .settings import MODEL_FILES, MODELS

TILE = 512                                    # pixels
GRID = 8                                      # vectors per side of a tile
PROMPT = "<|begin_of_text|>User:{}Describe the image.<end_of_utterance>\nAssistant:"
QUESTION_END = "<end_of_utterance>" * 10      # the network was trained with these at the end of a question


@dataclass(frozen=True)
class Plan:
    """How a page is cut: size in pixels and number of tile rows and columns."""

    first: tuple[int, int]                    # width, height with the long side at the wanted length
    width: int                                # both sides rounded up to full tiles
    height: int
    rows: int
    cols: int


def plan(width: float, height: float, long_edge: int, squeeze: float = 0.1) -> Plan:
    """Sizes as in the image processor of the model (Idefics 3), with one difference.

    The original always rounds up to full tiles. A US letter page would then need a fourth column for
    the last 9 % of a tile. Here a page may be squeezed by up to `squeeze` tiles instead: 13 tiles
    instead of 17 at the same resolution as an A4 page. A4 pages are cut exactly as in the original.
    """
    def even(value: float) -> int:
        return int(value) + int(value) % 2

    def full(value: float) -> int:
        return max(1, math.ceil(value / TILE - squeeze)) * TILE

    ratio = width / height
    first = (long_edge, even(long_edge / ratio)) if width >= height else (even(long_edge * ratio), long_edge)
    ratio = first[0] / first[1]
    if first[0] >= first[1]:
        w = full(first[0])
        h = full(int(w / ratio))
    else:
        h = full(first[1])
        w = full(int(h * ratio))
    return Plan(first, w, h, h // TILE, w // TILE)


def tiles(image: Image.Image, cut: Plan) -> np.ndarray:
    """The tiles row by row and the whole page as one small tile at the end: n x 512 x 512 x 3."""
    if image.size != cut.first:
        image = image.resize(cut.first, Image.Resampling.LANCZOS)
    page = image.resize((cut.width, cut.height), Image.Resampling.LANCZOS)
    parts = [page.crop((c * TILE, r * TILE, (c + 1) * TILE, (r + 1) * TILE))
             for r in range(cut.rows) for c in range(cut.cols)]
    if len(parts) > 1:
        parts.append(page.resize((TILE, TILE), Image.Resampling.LANCZOS))
    return np.stack([np.asarray(p, np.uint8) for p in parts])


def prompt(cut: Plan) -> str:
    """Text around the picture: every tile is announced with its row and column."""
    whole = "<fake_token_around_image><global-img>" + "<image>" * GRID ** 2 + "<fake_token_around_image>"
    if cut.rows * cut.cols == 1:
        return PROMPT.format(whole)
    text = ""
    for r in range(cut.rows):
        for c in range(cut.cols):
            text += f"<fake_token_around_image><row_{r + 1}_col_{c + 1}>" + "<image>" * GRID ** 2
        text += "\n"
    return PROMPT.format(text + "\n" + whole)


def places(cut: Plan) -> np.ndarray:
    """Place of every image vector on the page: x0, y0, x1, y1 as a share of the page (0 to 1)."""
    def grid(x0: float, y0: float, w: float, h: float) -> list[tuple[float, float, float, float]]:
        return [(x0 + w * j / GRID, y0 + h * i / GRID, x0 + w * (j + 1) / GRID, y0 + h * (i + 1) / GRID)
                for i in range(GRID) for j in range(GRID)]
    out = []
    if cut.rows * cut.cols > 1:
        for r in range(cut.rows):
            for c in range(cut.cols):
                out += grid(c / cut.cols, r / cut.rows, 1 / cut.cols, 1 / cut.rows)
    return np.array(out + grid(0, 0, 1, 1), np.float32)


class PageReader:
    """The network in two parts: tiles -> 64 vectors each, then all vectors of a page together.

    The first part does nearly all of the work.
    """

    def __init__(self, folder: Path | None = None, device: str | None = None):
        import openvino as ov
        from transformers import AutoTokenizer

        self.folder = folder or MODELS / MODEL_FILES["vision"].folder
        self.core = ov.Core()
        graphics = [d for d in self.core.available_devices if d.startswith("GPU")
                    and "intel" in self.core.get_property(d, "FULL_DEVICE_NAME").lower()]
        self.device = device or (graphics[0] if graphics else "CPU")
        self.core.set_property({"CACHE_DIR": str(self.folder / "compiled")})
        self.tokenizer = AutoTokenizer.from_pretrained(self.folder)
        config = json.loads((self.folder / "config.json").read_text(encoding="utf-8"))
        self.image_id = config["image_token_id"]
        if not all((self.folder / part).exists() for part in ("tile.xml", "page.xml", "words.npy")):
            convert(self.folder)
        self.words = np.load(self.folder / "words.npy", mmap_mode="r")

    @cached_property
    def tile_model(self):
        """The first part; loaded only if pages are read (questions do not need it)."""
        return self.core.compile_model(self.folder / "tile.xml", self.device)

    @lru_cache(maxsize=8)                                              # noqa: B019 - one reader per program
    def page_model(self, length: int, device: str):
        """The second part, prepared for one number of vectors (pages of one shape have the same)."""
        model = self.core.read_model(self.folder / "page.xml")
        model.reshape([1, length, self.words.shape[1]])
        return self.core.compile_model(model, device)

    def read_page(self, image: Image.Image, cut: Plan) -> np.ndarray:
        """All vectors of a page: words of the prompt and image places, length 1 each."""
        seen = np.concatenate([self.tile_model(tile[None])[0] for tile in network_input(image, cut)])
        ids = np.array(self.tokenizer(prompt(cut))["input_ids"])
        vectors = np.array(self.words[ids], np.float32)
        vectors[ids == self.image_id] = seen.reshape(-1, seen.shape[-1])
        return self.page_model(len(ids), self.device)(vectors[None])[0][0]

    def image_rows(self, cut: Plan) -> np.ndarray:
        """Which vectors of read_page are image places (in the order of `places`)."""
        return np.flatnonzero(np.array(self.tokenizer(prompt(cut))["input_ids"]) == self.image_id)

    def read_questions(self, questions: Sequence[str]) -> list[Tokens]:
        """Vectors of questions, made on the processor; positions belong to the text of the question."""
        model = self.core.compile_model(self.folder / "page.xml", "CPU")
        out = []
        for question in questions:
            coded = self.tokenizer(question + QUESTION_END, return_offsets_mapping=True)
            vectors = model(np.array(self.words[coded["input_ids"]], np.float32)[None])[0][0]
            out.append(Tokens(vectors, np.array(coded["offset_mapping"])))
        return out


def network_input(image: Image.Image, cut: Plan) -> np.ndarray:
    """The tiles of a page as numbers between -1 and 1: tiles x colours x height x width."""
    return tiles(image, cut).transpose(0, 3, 1, 2).astype(np.float32) / 127.5 - 1.0


def name_in_network(name: str) -> str:
    """The weight file has one level more in its names than the network of the library."""
    return re.sub(r"^model\.(vision_model\.(?=vision_model\.))?", "", name)


def convert(folder: Path) -> None:
    """Writes the two parts of the network in the format of OpenVINO (once, about a minute)."""
    import openvino as ov
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel

    config = AutoConfig.from_pretrained(folder)
    model = AutoModel.from_config(config, attn_implementation="sdpa").eval()
    weights = {name_in_network(name): value.float()
               for name, value in load_file(folder / "model.safetensors").items()}
    missing, _ = model.load_state_dict(weights, strict=False, assign=True)      # assign: no second copy
    model.requires_grad_(False)
    if missing:
        raise ValueError(f"weights are missing: {missing[:5]}")
    head = load_file(folder / "1_Dense" / "model.safetensors")
    np.save(folder / "words.npy", model.text_model.embeddings.tok_embeddings.weight.detach().numpy()
            .astype(np.float16))

    class Tile(torch.nn.Module):
        def forward(self, pixels):
            return model.connector(model.vision_model(pixel_values=pixels).last_hidden_state)

    class PageText(torch.nn.Module):
        def forward(self, vectors):
            hidden = model.text_model(inputs_embeds=vectors).last_hidden_state
            small = hidden @ head["linear.weight"].T + head["linear.bias"]
            return torch.nn.functional.normalize(small, dim=-1)

    size = config.text_config.hidden_size
    with torch.inference_mode():
        one = ov.convert_model(Tile().eval(), example_input=torch.zeros(1, 3, TILE, TILE),
                               input=[1, 3, TILE, TILE])
        ov.save_model(one, folder / "tile.xml", compress_to_fp16=True)
        two = ov.convert_model(PageText().eval(), example_input=torch.zeros(1, 200, size),
                               input=[1, -1, size])
        ov.save_model(two, folder / "page.xml", compress_to_fp16=True)
