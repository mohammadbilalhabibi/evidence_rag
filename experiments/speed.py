"""How long does a question take, and how much memory does the assistant need?

    python -m experiments.speed industrial --no-answers      # finding and marking in 5,244 pages
    python -m experiments.speed hr                           # everything, 1,110 pages

Run it alone: other programs on the computer make every number worse. The load of the processor by
other programs is measured before and during the questions, and stored with the result.
"""

import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import psutil

from evidence_rag.app import MAY_REFUSE
from evidence_rag.assistant import Assistant
from evidence_rag.data import load_pages, load_questions
from evidence_rag.settings import DATASETS, EDGE, RESULTS, SEED

from .state import begin

WARM_UP = 4


def family() -> list[psutil.Process]:
    """This program and the language model it started."""
    me = psutil.Process()
    return [me, *me.children(recursive=True)]


def busy() -> tuple[float, float, float]:
    """Seconds that only differences make sense of: work of all programs, of this one, time of all cores."""
    times = psutil.cpu_times()
    own = sum(p.cpu_times().user + p.cpu_times().system for p in family())
    return times.user + times.system, own, time.perf_counter() * (os.cpu_count() or 1)


def load_of_others(start: tuple[float, float, float], end: tuple[float, float, float]) -> float:
    """Share of the whole processor that other programs used between two calls of `busy`, in percent."""
    everything, own, whole = (b - a for a, b in zip(start, end))
    return max(0.0, 100 * (everything - own) / max(whole, 1e-9))


def memory() -> dict[str, float]:
    """Memory in GB: what is in the memory chips now, and what the programs asked for (Windows only)."""
    infos = [p.memory_info() for p in family()]
    out = {"in memory": sum(i.rss for i in infos) / 1e9}
    if all(hasattr(i, "private") for i in infos):
        out["asked for"] = sum(i.private for i in infos) / 1e9
    return {k: round(v, 2) for k, v in out.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=DATASETS)
    parser.add_argument("--images", action="store_true", help="also use the pictures of the pages")
    parser.add_argument("--no-answers", action="store_true", help="without the language model and the checks")
    parser.add_argument("--questions", type=int, default=40)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    begin(args.name)
    before = psutil.cpu_percent(interval=4)
    if before > 10:
        sys.exit(f"other programs use {before:.0f} % of the processor; try again later")
    questions = load_questions(args.name)
    some = np.random.default_rng(SEED).permutation(len(questions))[:args.questions + WARM_UP]
    laps: dict[str, list[float]] = {}
    assistant = Assistant([args.name], EDGE if args.images else None, not args.no_answers, args.threads,
                          MAY_REFUSE)
    try:
        for turn, i in enumerate(some):
            if turn == WARM_UP:
                start = busy()
            language = ("en", "de")[turn % 2]
            reply = assistant.ask(questions[i].text[language], args.name, answer=not args.no_answers,
                                  language=language)
            if turn >= WARM_UP:
                for step, seconds in reply.seconds.items():
                    key = f"{step} ({'German' if language == 'de' else 'English'})" \
                        if step == "read the question" else step
                    laps.setdefault(key, []).append(seconds)
                laps.setdefault("page and marks, together", []).append(
                    sum(v for k, v in reply.seconds.items() if k != "write and check"))
        during, used = load_of_others(start, busy()), memory()
    finally:
        assistant.close()
    out = {"computer": f"{platform.processor()}, {psutil.virtual_memory().total / 1e9:.0f} GB memory",
           "threads": args.threads, "cores": os.cpu_count(), "questions": args.questions,
           "pages": len(load_pages(args.name)), "short answers": not args.no_answers,
           "load of other programs, %": {"before": before, "during": round(during, 1)}, "memory, GB": used,
           "steps": {step: {"median": round(float(np.median(v)), 3), "count": len(v),
                            "p95": round(float(np.percentile(v, 95)), 3)} for step, v in laps.items()}}
    file = RESULTS / "speed.json"
    known = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    file.write_text(json.dumps(known | {args.name: out}, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
