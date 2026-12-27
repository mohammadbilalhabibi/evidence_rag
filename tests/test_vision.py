"""Cutting a page into tiles and finding the way back from a vector to its place on the page."""

import numpy as np
import pytest
from PIL import Image

from evidence_rag.vision import GRID, TILE, name_in_network, places, plan, prompt, tiles


@pytest.mark.parametrize("width, height, edge, rows, cols", [
    (1654, 2339, 2048, 4, 3), (1700, 2200, 2048, 4, 3), (2339, 1654, 2048, 3, 4), (1654, 2339, 1024, 2, 2),
    (1000, 1600, 2048, 4, 3), (900, 900, 512, 1, 1)])
def test_number_of_tiles(width, height, edge, rows, cols):
    cut = plan(width, height, edge)
    assert (cut.rows, cut.cols) == (rows, cols)
    assert (cut.height, cut.width) == (rows * TILE, cols * TILE)
    assert len(tiles(Image.new("RGB", (width, height)), cut)) == rows * cols + (rows * cols > 1)


def test_without_squeezing_the_rule_is_the_one_of_the_library():
    assert plan(1700, 2200, 2048, squeeze=0).cols == 4                     # letter paper: 17 tiles
    assert plan(1654, 2339, 2048, squeeze=0) == plan(1654, 2339, 2048)     # A4: no difference


def test_every_vector_knows_its_place():
    """A page with one dark spot: only the vectors whose place touches the spot see something dark."""
    width, height = 1654, 2339
    page = np.full((height, width, 3), 255, np.uint8)
    spot = (0.62, 0.35, 0.66, 0.37)                                        # share of the page
    page[int(spot[1] * height):int(spot[3] * height), int(spot[0] * width):int(spot[2] * width)] = 0
    cut = plan(width, height, 2048)
    parts = tiles(Image.fromarray(page), cut)
    step = TILE // GRID
    dark = [part[i * step:(i + 1) * step, j * step:(j + 1) * step].min() < 100
            for part in parts for i in range(GRID) for j in range(GRID)]
    area = places(cut)
    assert len(area) == len(dark) == (cut.rows * cut.cols + 1) * GRID ** 2
    x0, y0, x1, y1 = area.T
    touches = (x0 < spot[2]) & (x1 > spot[0]) & (y0 < spot[3]) & (y1 > spot[1])
    small = np.minimum(area[:, 2], spot[2]) - np.maximum(area[:, 0], spot[0]) < 0.002      # only a thin edge
    assert np.array_equal(np.array(dark)[~small], touches[~small]) and sum(dark) >= 3


def test_prompt_announces_all_tiles_in_order():
    text = prompt(plan(1654, 2339, 1024))
    assert text.count("<image>") == 5 * GRID ** 2
    order = [text.index(f"<row_{r}_col_{c}>") for r, c in ((1, 1), (1, 2), (2, 1), (2, 2))]
    assert order == sorted(order) and text.index("<global-img>") > order[-1]


@pytest.mark.parametrize("in_file, in_network", [
    ("model.vision_model.vision_model.encoder.layers.0.mlp.fc1.bias",
     "vision_model.encoder.layers.0.mlp.fc1.bias"),
    ("model.text_model.layers.3.attn.Wo.weight", "text_model.layers.3.attn.Wo.weight"),
    ("model.connector.modality_projection.weight", "connector.modality_projection.weight")])
def test_names_of_the_weight_file(in_file, in_network):
    assert name_in_network(in_file) == in_network
