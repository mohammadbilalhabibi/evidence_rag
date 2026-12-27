"""Which version of the code and of the trained models made a result?

Saved tables, trained models and result files carry checksums. A step stops if it would mix results of
different versions, and the questions about the aircraft manuals can only be used after the freeze.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import evidence_rag
from evidence_rag.pages import READING, stamp
from evidence_rag.settings import PROJECT, RESULTS

PACKAGE = Path(evidence_rag.__file__).parent
TRAINED = PACKAGE / "trained"                  # small models that belong to the code
FINAL = "industrial"                           # the documents of the final test
FROZEN = "frozen.json"
AGAIN = "EVIDENCE_AGAIN"                       # reason for a second run, it is noted in the result
# everything that decides about the signals of a page, besides the code that reads the pages
SIGNALS = ("bm25.py", "boxes.py", "dense.py", "evidence.py", "fusion.py", "late.py", "refuse.py",
           "search.py", "signals.py", "vision.py")
# files that only show, count or explain results and cannot change them
FREE = {"app.py", "show.py", "report.py", "figures.py", "review.py", "prepared.py", "speed.py",
        "freeze.py"}


def trained(file: str) -> Path:
    """Place of a trained scorer or judge; both are small text files."""
    TRAINED.mkdir(exist_ok=True)
    return TRAINED / file


def checksum(path: Path) -> str:
    """SHA-256 of a file; line ends do not matter."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def code_state() -> str:
    """Checksum of all code that makes the signals of a page."""
    return stamp([(PACKAGE / file).read_text(encoding="utf-8") for file in (*SIGNALS, *READING)])


def signal_state(pictures: bool) -> str:
    """Checksum of the code and of the box scorer that make the signals of a page.

    The judge only fits to signals that are made exactly like the ones it was trained with.
    """
    scorer = trained(f"box_scorer{'_pictures' if pictures else ''}.json")
    return stamp(code_state(), scorer.read_text(encoding="utf-8") if scorer.exists() else "")


def loaded_code() -> dict[str, str]:
    """Checksums of the files of this project that the running program uses.

    Some libraries give a module a file name that does not exist (torch: "_classes.py").
    """
    files = {Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m, "__file__", None)}
    return {p.relative_to(PROJECT).as_posix(): checksum(p) for p in sorted(files)
            if PROJECT in p.parents and p.suffix == ".py" and p.name not in FREE and "tests" not in p.parts
            and p.is_file()}


def checksums() -> dict[str, str]:
    """All code, all trained models and the results on the EU reports (they hold the limits)."""
    files = [p for folder in ("evidence_rag", "experiments") for p in sorted((PROJECT / folder).rglob("*"))
             if p.suffix in (".py", ".json") and p.name not in FREE]
    return {p.relative_to(PROJECT).as_posix(): checksum(p) for p in [*files, *sorted(RESULTS.glob("hr_*"))]}


def changed_since_freeze() -> list[str]:
    old, now = json.loads((RESULTS / FROZEN).read_text(encoding="utf-8"))["files"], checksums()
    return sorted(k for k in old.keys() | now.keys() if old.get(k) != now.get(k))


def begin(name: str) -> None:
    """Every experiment calls this first. The final test needs the frozen state, unchanged."""
    if name != FINAL or os.environ.get(AGAIN):
        return
    if not (RESULTS / FROZEN).exists():
        sys.exit("the questions about the manuals are only for the final test: run experiments.freeze first")
    if changed := changed_since_freeze():
        sys.exit(f"changed since the freeze: {changed}. To run it anyway, name the reason in {AGAIN}")


def origin(name: str, path: Path) -> dict:
    """What a result file says about the version that made it."""
    note: dict = {"code": loaded_code()}
    if name == FINAL:
        again = os.environ.get(AGAIN)
        if path.exists() and not again:
            sys.exit(f"{path} exists: the final test runs once. To repeat it, name the reason in {AGAIN}")
        frozen = RESULTS / FROZEN
        note["frozen state"] = checksum(frozen) if frozen.exists() else "none"
        if again:
            note |= {"repeated because": again,
                     "changed since the freeze": changed_since_freeze() if frozen.exists() else "no freeze"}
    return note
