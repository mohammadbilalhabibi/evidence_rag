"""Downloads from a small web server on this computer: continue, check, read only some columns."""

import hashlib
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from evidence_rag.download import fetch, fetch_columns


@pytest.fixture
def server():
    """Serves `files` and writes down which bytes were asked for."""
    files, asked = {}, []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            data = files.get(self.path.lstrip("/"))
            if data is None:
                self.send_error(404)
                return
            first, last = 0, len(data) - 1
            if wanted := re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range", "")):
                first, last = int(wanted[1]), min(last, int(wanted[2] or last))
                if first >= len(data):
                    self.send_error(416)
                    return
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {first}-{last}/{len(data)}")
            else:
                self.send_response(200)
            asked.append((first, last))
            self.send_header("Content-Length", str(last - first + 1))
            self.end_headers()
            self.wfile.write(data[first:last + 1])

        def log_message(self, *_):
            pass

    web = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{web.server_port}", files, asked
    web.shutdown()
    web.server_close()


def test_a_half_finished_file_is_continued_and_checked(server, tmp_path):
    base, files, asked = server
    data = bytes(np.random.default_rng(0).integers(0, 256, 300_000, np.uint8))
    files["model"] = data
    (tmp_path / "model.part").write_bytes(data[:100_000])
    out = fetch(f"{base}/model", tmp_path / "model", hashlib.sha256(data).hexdigest())
    assert out.read_bytes() == data and asked == [(100_000, 299_999)]
    assert not (tmp_path / "model.part").exists()


def test_a_wrong_checksum_leaves_no_file(server, tmp_path):
    base, files, _ = server
    files["model"] = b"something else"
    with pytest.raises(OSError, match="checksum"):
        fetch(f"{base}/model", tmp_path / "model", "0" * 64)
    assert list(tmp_path.iterdir()) == []


def test_only_the_small_columns_are_downloaded(server, tmp_path):
    base, files, asked = server
    pictures = [np.random.default_rng(i).bytes(400_000) for i in range(6)]
    table = pa.table({"corpus_id": list(range(6)), "image": pictures, "doc_id": ["a"] * 6,
                      "markdown": [f"text of page {i}" for i in range(6)],
                      "page_number_in_doc": list(range(6))})
    pq.write_table(table, tmp_path / "remote.parquet", row_group_size=3)
    files["corpus"] = (tmp_path / "remote.parquet").read_bytes()
    out = pq.read_table(fetch_columns(f"{base}/corpus", tmp_path / "corpus.parquet"))
    assert out.column_names == ["corpus_id", "doc_id", "markdown", "page_number_in_doc"]
    assert out["markdown"].to_pylist() == table["markdown"].to_pylist()
    assert sum(last - first + 1 for first, last in asked) < 0.2 * len(files["corpus"])
