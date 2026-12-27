"""The pages of one domain together with their layout, and pictures of the pages.

    python -m evidence_rag.pages hr             # cuts all pages into blocks (about half a minute)
"""

import argparse
import hashlib
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image

from .data import Box, Label, Page, load_pages
from .layout import PageLayout, layout, load_layouts, save_layouts
from .settings import CACHE, DATA, DATASETS, LABEL_DPI

READING = ("pdftext.py", "regions.py", "layout.py")        # the code that decides about texts and boxes


def pdf_path(name: str, doc: str) -> Path:
    return DATA / name / "pdfs" / f"{doc}.pdf"


def cut(path: Path, numbers: list[int]) -> list[PageLayout]:
    """Blocks of some pages of one document."""
    pdf = pdfium.PdfDocument(path)
    out = []
    for number in numbers:
        page = pdf[number]
        out.append(layout(page))
        page.close()
    pdf.close()
    return out


def stamp(*parts: object) -> str:
    """Short checksum that tells from what a saved file was made."""
    return hashlib.sha256(repr(parts).encode("utf-8", "surrogatepass")).hexdigest()[:16]


def layouts(name: str, pages: Sequence[Page] | None = None, workers: int = 1) -> list[PageLayout]:
    """Blocks of all pages in the order of the data set.

    They are kept in the cache and made again if the documents or the code that reads them changed.
    """
    path, note = CACHE / name / "layout.jsonl.gz", CACHE / name / "layout.txt"
    pages = pages or load_pages(name)
    code = [(Path(__file__).parent / file).read_text(encoding="utf-8") for file in READING]
    sizes = [pdf_path(name, doc).stat().st_size for doc in dict.fromkeys(p.doc for p in pages)]
    made_from = stamp(code, [(p.doc, p.number) for p in pages], sizes)
    if path.exists() and note.exists() and note.read_text(encoding="utf-8") == made_from:
        return load_layouts(path)
    jobs = []
    for doc, group in groupby(pages, key=lambda p: p.doc):
        numbers = [p.number for p in group]
        jobs += [(pdf_path(name, doc), numbers[i:i + 50]) for i in range(0, len(numbers), 50)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(cut, *zip(*jobs)))
    else:
        parts = [cut(*job) for job in jobs]
    out = [page for part in parts for page in part]
    path.parent.mkdir(parents=True, exist_ok=True)
    save_layouts(path, out)
    note.write_text(made_from, encoding="utf-8")
    return out


def page_text(page: PageLayout) -> tuple[str, list[int]]:
    """Text of a page made of its blocks, and the position where each block begins."""
    text, starts = "", []
    for block in page.blocks:
        starts.append(len(text))
        text += block.text + "\n"
    return text, starts


def picture(name: str, page: Page, dpi: float = LABEL_DPI) -> Image.Image:
    """The visible part of the page as an image, like in a PDF viewer."""
    pdf = pdfium.PdfDocument(pdf_path(name, page.doc))
    try:
        return pdf[page.number].render(scale=dpi / 72).to_pil().convert("RGB")
    finally:
        pdf.close()


def human_boxes(label: Label, page: PageLayout) -> dict[int, list[Box]]:
    """What each person marked, in points of the visible page like the blocks.

    The data set gives pixels at 200 dpi on a picture of the whole sheet of paper. Some manuals show only
    a part of the sheet (the print shop cuts the rest off), so their boxes have to be moved.
    """
    left, top = page.cut
    move = (left, top, left, top)
    return {person: [tuple(v * 72 / LABEL_DPI - m for v, m in zip(box, move)) for box in zone]
            for person, zone in label.zones.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=DATASETS)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    found = layouts(args.name, workers=args.workers)
    blocks = [b for page in found for b in page.blocks]
    kinds = {k: sum(b.kind == k for b in blocks) for k in ("text", "table", "figure")}
    empty = sum(not any(b.text for b in page.blocks) for page in found)
    print(f"{len(found)} pages, {len(blocks)} blocks {kinds}, {empty} pages without any text")


if __name__ == "__main__":
    main()
