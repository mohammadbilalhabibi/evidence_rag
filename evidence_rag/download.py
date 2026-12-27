"""Downloads documents, labels and model weights into the data folder.

    python -m evidence_rag.download hr              # about 60 MB: 14 reports, questions, human labels
    python -m evidence_rag.download industrial      # about 640 MB: 27 maintenance manuals
    python -m evidence_rag.download models          # the model weights, see README.md for the sizes
    python -m evidence_rag.download vision          # only for --images: the model that reads page pictures
    python -m evidence_rag.download llama           # Windows: the program that runs the answer model

The page images of the data set (2.5 GB) are not needed: the pages are drawn from the PDFs. The page
text sits in the same parquet files as the images, so only the byte ranges of the small columns are
fetched. Files that are already there are skipped and interrupted downloads continue.
"""

import argparse
import hashlib
import io
import json
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pyarrow.parquet as pq

from .settings import DATA, DATASETS, MODEL_FILES, MODELS, Dataset, Model

HOST = "https://huggingface.co"
COLUMNS = ("corpus_id", "doc_id", "markdown", "page_number_in_doc")
FOOTER = 1 << 18                              # the last 256 kB of a parquet file hold its table of contents
CHUNK = 1 << 16
LLAMA = "https://github.com/ggml-org/llama.cpp/releases/download/b13710/llama-b13710-bin-win-cpu-x64.zip"
LLAMA_SHA256 = "bcb60afc6f5d6ef4bb534fc150429d91862a2d1596aa6a7994a03464664593b8"


def request(url: str, first: int | None = None, last: int | None = None):
    """Opens a URL, if wanted only for the bytes first..last."""
    headers = {"User-Agent": "python-urllib"}
    if first is not None:
        headers["Range"] = f"bytes={first}-{'' if last is None else last}"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)


def size_of(url: str) -> int:
    with request(url, 0, 0) as r:
        return int(r.headers["Content-Range"].rpartition("/")[2])


def fetch(url: str, out: Path, sha256: str | None = None, tries: int = 20) -> Path:
    """Downloads one file; continues a half-finished one and checks the checksum if there is one."""
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    print(f"  {out}", flush=True)
    for attempt in range(tries):
        have = part.stat().st_size if part.exists() else 0
        try:
            with request(url, have) as r, part.open("ab" if r.status == 206 else "wb") as f:
                while block := r.read(CHUNK):
                    f.write(block)
            break
        except urllib.error.HTTPError as e:
            if e.code == 416:                                      # nothing is missing any more
                break
            if e.code in (401, 403, 404):
                raise
            time.sleep(min(60, 2 ** attempt))
        except OSError:
            time.sleep(min(60, 2 ** attempt))
    else:
        raise OSError(f"could not download {url}")
    if sha256:
        with part.open("rb") as f:
            found = hashlib.file_digest(f, "sha256").hexdigest()
        if found != sha256:
            part.unlink()
            raise OSError(f"wrong checksum: {url}")
    part.replace(out)
    return out


class PartialFile(io.RawIOBase):
    """Looks like a complete file, but only some byte ranges of it are known."""

    def __init__(self, size: int):
        self.size, self.at, self.parts = size, 0, []

    def add(self, first: int, data: bytes) -> None:
        self.parts.append((first, data))

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, offset: int, whence: int = 0) -> int:
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def read(self, n: int = -1) -> bytes:
        end = self.size if n is None or n < 0 else min(self.size, self.at + n)
        if end <= self.at:
            return b""
        for first, data in self.parts:
            if first <= self.at and end <= first + len(data):
                out = data[self.at - first:end - first]
                self.at = end
                return out
        raise OSError(f"the bytes {self.at} to {end} were not downloaded")

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def column_ranges(metadata: pq.FileMetaData, names: tuple[str, ...]) -> list[tuple[int, int]]:
    """First and last byte of every piece of the wanted columns; near pieces are joined."""
    ranges = []
    for g in range(metadata.num_row_groups):
        for c in range(metadata.num_columns):
            column = metadata.row_group(g).column(c)
            if column.path_in_schema.split(".")[0] in names:
                starts = [s for s in (column.dictionary_page_offset, column.data_page_offset) if s]
                ranges.append((min(starts), min(starts) + column.total_compressed_size - 1))
    joined: list[tuple[int, int]] = []
    for first, last in sorted(ranges):
        if joined and first - joined[-1][1] <= CHUNK:
            joined[-1] = (joined[-1][0], max(last, joined[-1][1]))
        else:
            joined.append((first, last))
    return joined


def fetch_columns(url: str, out: Path, names: tuple[str, ...] = COLUMNS) -> Path:
    """Reads a few columns of a large remote parquet file without downloading the rest."""
    if out.exists():
        return out
    size = size_of(url)
    file = PartialFile(size)
    with request(url, max(0, size - FOOTER), size - 1) as r:
        file.add(max(0, size - FOOTER), r.read())
    for first, last in column_ranges(pq.ParquetFile(file).metadata, names):
        with request(url, first, last) as r:
            file.add(first, r.read())
    table = pq.ParquetFile(file).read(columns=list(names))
    out.parent.mkdir(parents=True, exist_ok=True)
    draft = out.with_name(out.name + ".part")
    pq.write_table(table, draft, compression="zstd")
    draft.replace(out)
    print(f"  {out} ({table.num_rows} pages)", flush=True)
    return out


def checksums(kind: str, repo: str, revision: str) -> dict[str, str | None]:
    """All file names of a repository with the checksum of the large ones."""
    with request(f"{HOST}/api/{kind}/{repo}/revision/{revision}?blobs=true") as r:
        files = json.load(r)["siblings"]
    return {f["rfilename"]: (f.get("lfs") or {}).get("sha256") for f in files}


def download_dataset(data: Dataset) -> None:
    """Labels, questions, page text and PDFs of one domain."""
    print(data.repo)
    base, folder = f"{HOST}/datasets/{data.repo}/resolve/{data.revision}", DATA / data.name
    known = checksums("datasets", data.repo, data.revision)
    for kind in ("queries", "qrels", "documents_metadata"):
        name = f"{kind}/test-00000-of-00001.parquet"
        fetch(f"{base}/{name}", folder / f"{kind}.parquet", known[name])
    for i in range(data.corpus_files):
        name = f"corpus/test-{i:05d}-of-{data.corpus_files:05d}.parquet"
        fetch_columns(f"{base}/{name}", folder / f"corpus_{i}.parquet")
    for name in sorted(known):
        if name.endswith(".pdf"):
            fetch(f"{base}/{name}", folder / name, known[name])


def download_model(model: Model) -> None:
    """The needed files of one model."""
    print(model.repo)
    known = checksums("models", model.repo, model.revision)
    for name in model.files:
        fetch(f"{HOST}/{model.repo}/resolve/{model.revision}/{name}", MODELS / model.folder / name,
              known[name])


def download_llama() -> None:
    """llama.cpp for Windows. On Linux and macOS install it with a package manager."""
    if sys.platform != "win32":
        print("please install llama.cpp yourself; llama-server is searched on the PATH")
        return
    folder = DATA / "llama.cpp"
    if not list(folder.rglob("llama-server.exe")):
        archive = fetch(LLAMA, folder / "llama.zip", LLAMA_SHA256)
        with zipfile.ZipFile(archive) as z:
            z.extractall(folder / "b13710")
        archive.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", nargs="+", choices=[*DATASETS, "models", *MODEL_FILES, "llama"])
    wanted = parser.parse_args().what
    for name, data in DATASETS.items():
        if name in wanted:
            download_dataset(data)
    for name, model in MODEL_FILES.items():
        if name in wanted or ("models" in wanted and name != "vision"):
            download_model(model)
    if "llama" in wanted:
        download_llama()


if __name__ == "__main__":
    main()
