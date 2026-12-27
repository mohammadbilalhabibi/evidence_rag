"""Prepares a set of documents for the search. Everything is computed once and kept in the cache.

    python -m evidence_rag.build hr                     # reads the text of all pages
    python -m evidence_rag.build hr --images            # also reads every page as a picture (slow)
    python -m evidence_rag.build mine                   # your own PDFs in the folder data/mine/pdfs

An interrupted run continues where it stopped.
"""

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .data import Page, load_pages
from .dense import SentenceModel, passages
from .late import TextModel, TokenIndex, Tokens
from .pages import layouts, page_text, picture, stamp
from .settings import CACHE, EDGE

PART = 1000                                    # passages that are saved together
FULL = 2048                                    # long side of a page image in the original model


def pause() -> None:
    """Long runs can be cut into time slots: from the time in HEAVY_STOP_AT on, the program ends with
    code 98. All finished parts are saved, and the same command continues with the next part.
    """
    if time.time() > float(os.environ.get("HEAVY_STOP_AT", "inf")):
        print("time slot is over; start the same command again to continue", flush=True)
        sys.exit(98)


def image_system(edge: int) -> str:
    """Name of an image index: vision, or for example vision1024 for smaller pictures."""
    return "vision" if edge == FULL else f"vision{edge}"


def index_folder(name: str, system: str) -> Path:
    return CACHE / name / "index" / system


def claim(folder: Path, made_from: dict[str, str]) -> None:
    """Writes down what an index is made from, and stops if the folder holds one of something else.

    Without this, a changed text or a changed document would silently be searched with old vectors.
    """
    note = folder / "made_from.json"
    if note.exists() or (folder / "starts.npy").exists():
        old = json.loads(note.read_text(encoding="utf-8")) if note.exists() else {}
        other = [key for key, value in made_from.items() if old.get(key) != value]
        if other:
            sys.exit(f"{folder} was made from other {', '.join(other)}. "
                     "Delete this folder and run python -m evidence_rag.build again.")
        return
    folder.mkdir(parents=True, exist_ok=True)
    note.write_text(json.dumps(made_from), encoding="utf-8")


def text_index(name: str, pages: Sequence[Page], threads: int = 4) -> TokenIndex:
    """Word piece vectors of all pages (ColBERT)."""
    folder = index_folder(name, "colbert")
    texts = [page_text(p)[0] for p in layouts(name, pages)]
    if not any(text.strip() for text in texts):
        sys.exit("No page has a text layer. Scanned pages are not read; they need text recognition first.")
    claim(folder, {"texts": stamp(texts)})
    if (folder / "starts.npy").exists():
        return TokenIndex.load(folder)
    model = TextModel(threads=threads)
    return TokenIndex.create(folder, texts, lambda t: model.encode(t, "document", 4096, batch=2),
                             step=50, pause=pause)


def passage_index(name: str, pages: Sequence[Page], threads: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Vectors of all passages (e5) and the page of each passage."""
    folder = index_folder(name, "e5")
    cut = [passages([b.text for b in page.blocks if b.text]) for page in layouts(name, pages)]
    texts = [text for page in cut for text in page]
    claim(folder, {"texts": stamp(texts)})
    if not (folder / "vectors.npy").exists():
        model, parts = SentenceModel(threads=threads), []
        for at in range(0, len(texts), PART):
            part = folder / f"part_{at:06d}.npy"
            parts.append(part)
            if not part.exists():
                pause()
                draft = part.with_suffix(".tmp.npy")
                np.save(draft, model.encode(texts[at:at + PART], "passage").astype(np.float16))
                draft.replace(part)
        np.save(folder / "vectors.npy", np.concatenate([np.load(part) for part in parts]))
        for part in parts:
            part.unlink()
    page_of = np.repeat(np.arange(len(cut)), [len(page) for page in cut])
    return np.load(folder / "vectors.npy").astype(np.float32), page_of


def picture_note(pages: Sequence[Page], edge: int) -> dict[str, str]:
    return {"pages": stamp([(p.doc, p.number) for p in pages]), "size": str(edge)}


def open_images(name: str, pages: Sequence[Page], edge: int = EDGE) -> TokenIndex:
    """The finished index of the page images."""
    folder = index_folder(name, image_system(edge))
    if not (folder / "starts.npy").exists():
        sys.exit(f"the page images are not read yet: python -m evidence_rag.build {name} --images {edge}")
    claim(folder, picture_note(pages, edge))
    return TokenIndex.load(folder)


def image_index(name: str, pages: Sequence[Page], edge: int = EDGE, device: str | None = None) -> TokenIndex:
    """Vectors of all pages read as pictures (ColModernVBERT). Every 20 pages are saved."""
    folder = index_folder(name, image_system(edge))
    if (folder / "starts.npy").exists():
        return open_images(name, pages, edge)
    from .vision import PageReader, plan
    reader = PageReader(device=device)
    claim(folder, picture_note(pages, edge))
    print(f"{len(pages)} pages on {reader.device}", flush=True)

    def encode(some: Sequence[Page]) -> list[Tokens]:
        out = []
        for page in some:
            image = picture(name, page)
            cut = plan(*image.size, edge)
            vectors, rows = reader.read_page(image, cut), reader.image_rows(cut)
            spans = np.zeros((len(vectors), 2), np.int32)          # number of the place on the page
            spans[rows, 0], spans[rows, 1] = np.arange(len(rows)), np.arange(len(rows)) + 1
            out.append(Tokens(vectors, spans))
        return out

    return TokenIndex.create(folder, pages, encode, step=20, pause=pause)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="folder below the data folder: hr, industrial or your own")
    parser.add_argument("--images", type=int, nargs="?", const=EDGE, metavar="PIXELS",
                        help=f"also read every page as a picture; long side in pixels ({EDGE})")
    parser.add_argument("--only-images", action="store_true")
    parser.add_argument("--device", help="OpenVINO name; without it the Intel graphics or the processor")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    pages, begin = load_pages(args.name), time.time()
    if not args.only_images:
        layouts(args.name, pages, workers=min(3, args.threads))
        print(f"layout of {len(pages)} pages ready after {time.time() - begin:.0f} s", flush=True)
        text_index(args.name, pages, args.threads)
        print(f"word vectors ready after {time.time() - begin:.0f} s", flush=True)
        passage_index(args.name, pages, args.threads)
        print(f"passages ready after {time.time() - begin:.0f} s", flush=True)
    if args.images:
        image_index(args.name, pages, args.images, args.device)
        print(f"page images ({args.images} pixels) ready after {time.time() - begin:.0f} s", flush=True)


if __name__ == "__main__":
    main()
