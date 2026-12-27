"""Writes down the state of the code, the trained models and the promise BEFORE the final test is run.

    python -m experiments.freeze --system "text and pictures"      # writes results/frozen.json
    python -m experiments.freeze --check                           # did anything change since then?

Files that only show, count or explain results are left out of the check. The questions, labels, documents
and model files are written down with their checksums as well; for this they are read as bytes, not opened.
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime

from evidence_rag.refuse import Judge
from evidence_rag.settings import CACHE, DATA, DATASETS, EDGE, MODELS, PROJECT, RESULTS

from .common import RIGHT
from .outcomes import WRONG_ANSWERS
from .state import FROZEN, changed_since_freeze, checksum, checksums, signal_state, trained


def outdated() -> list[str]:
    """Results on the EU reports that were made with another version of the code that they use."""
    out = []
    for path in sorted(RESULTS.glob("hr_*.json")):
        used = json.loads(path.read_text(encoding="utf-8")).get("code", {"unknown": ""})
        out += [f"{path.name} ({file})" for file, old in used.items()
                if not (PROJECT / file).exists() or checksum(PROJECT / file) != old]
    return out


def inputs() -> dict[str, str]:
    """SHA-256 of everything that was downloaded: questions, labels, documents and models."""
    files = [p for name in DATASETS for kind in ("*.parquet", "pdfs/*.pdf") for p in (DATA / name).glob(kind)]
    files += [p for p in MODELS.rglob("*") if p.is_file() and p.suffix != ".part"
              and p.parent.name != "compiled"]           # OpenVINO writes this folder again when it likes
    out = {}
    for path in sorted(files):
        with path.open("rb") as file:
            out[path.relative_to(DATA).as_posix()] = hashlib.file_digest(file, "sha256").hexdigest()
    return out


def made_from() -> dict[str, str]:
    """From which texts and pictures the saved search indexes and page layouts were made."""
    notes = [*CACHE.glob("*/layout.txt"), *CACHE.glob("*/index/*/made_from.json")]
    return {p.relative_to(CACHE).as_posix(): p.read_text(encoding="utf-8") for p in sorted(notes)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--system", choices=("text", "text and pictures"), help="which one is the final one")
    args = parser.parse_args()
    path = RESULTS / FROZEN
    if args.check:
        old, now = json.loads(path.read_text(encoding="utf-8")).get("inputs", {}), inputs()
        changed = changed_since_freeze()
        changed += sorted(k for k in old.keys() | now.keys() if old.get(k) != now.get(k))
        if changed:
            sys.exit(f"changed since the freeze: {changed}")
        print("nothing changed since the freeze that can change a result")
        return
    if path.exists():
        sys.exit(f"{path} exists; the state is only written once")
    decided = json.loads((RESULTS / "hr_compare.json").read_text(encoding="utf-8"))["decisions"]
    if args.system != decided["2 system"]["final system"]:
        sys.exit("name the final system with --system; it has to be the one that experiments.compare found")
    pictures = args.system != "text"
    judge = trained(f"judge{'_pictures' if pictures else ''}.json")
    if not judge.exists() or Judge.load(judge).made_from != signal_state(pictures):
        sys.exit(f"{judge.name} is missing or was trained with another version of the signals")
    if old := outdated():
        sys.exit(f"these results have to be made again before the freeze: {old}")
    path.write_text(json.dumps({
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "promise": f"at most {WRONG_ANSWERS:.0%} wrong answers if the topic is missing, "
                   "English and German questions together",
        "final system": args.system,
        "also measured": "the other of the two systems, only as a comparison; it cannot become the final one",
        "decisions": decided, "main number": "right place, % of the given answers (English)",
        "page images, long side in pixels": EDGE,
        "right place from F1": RIGHT, "files": checksums(), "inputs": inputs(),
        "indexes": made_from()}, indent=1), encoding="utf-8")
    print("frozen:", path)


if __name__ == "__main__":
    main()
