"""Do German questions still work if they sound like everyday German?

    python -m experiments.everyday hr

The German questions of the data set were translated from English by a machine, so translating them
back is probably easier than translating a real question. This small test uses 40 of the questions,
written again in other, simpler words (everyday_german.json).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from evidence_rag.data import load_pages, load_questions
from evidence_rag.fusion import fuse
from evidence_rag.translate import Translator

from .common import save, spread, table
from .retrieval import measure
from .scores import searcher

SYSTEMS = ("bm25", "colbert", "e5")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=["hr"])
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    pages, questions = load_pages(args.name), load_questions(args.name)
    pids = np.array([p.pid for p in pages])
    written = json.loads((Path(__file__).parent / "everyday_german.json").read_text("utf-8"))["questions"]
    rows = [int(k) for k in written]
    german = list(written.values())
    english = Translator(threads=args.threads).translate(german)
    new = {}
    for system in SYSTEMS:
        search = searcher(args.name, system, pages, args.threads)
        new[system] = {"de": search(german), "de_en": search(english)}
    values = {}
    for label, language in (("English question", "en"), ("German of the data set, translated", "de_en"),
                            ("German of the data set as it is", "de")):
        tables = {s: table(args.name, s, language)[rows] for s in SYSTEMS}
        values[f"{label}: three methods"] = fuse(list(tables.values()))
        values[f"{label}: e5-small"] = tables["e5"]
    values["everyday German, translated: three methods"] = fuse([new[s]["de_en"] for s in SYSTEMS])
    values["everyday German, translated: e5-small"] = new["e5"]["de_en"]
    values["everyday German as it is: e5-small"] = new["e5"]["de"]
    some = [questions[i] for i in rows]
    ndcg = {label: np.array(measure(scores, some, pids)["ndcg10"]) for label, scores in values.items()}
    out = {"questions": len(rows), "ndcg10": {label: spread(v) for label, v in ndcg.items()}}
    out["everyday minus data set, translated, three methods"] = spread(
        ndcg["everyday German, translated: three methods"]
        - ndcg["German of the data set, translated: three methods"])
    out["translated minus as it is, everyday German, e5-small"] = spread(
        ndcg["everyday German, translated: e5-small"] - ndcg["everyday German as it is: e5-small"])
    print(json.dumps(out, indent=1, ensure_ascii=False))
    for g, e in list(zip(german, english))[:10]:
        print("  ", g, "->", e)
    save(args.name, "everyday", out)


if __name__ == "__main__":
    main()
