"""Finding the right page: NDCG@10 and recall for every search method and language.

    python -m experiments.retrieval hr

Reads the tables written by experiments.scores. `de` is the German question as it is, `de_en` the
German question after a small translation model, `en` the English question.
"""

import argparse

import numpy as np

from evidence_rag.build import image_system
from evidence_rag.data import Question, load_pages, load_questions
from evidence_rag.fusion import fuse
from evidence_rag.metrics import ndcg, recall
from evidence_rag.settings import CACHE, DATASETS, EDGE

from .common import KINDS, question_has_kind, save, spread, table
from .state import begin

IMAGE, LARGE, SMALL = image_system(EDGE), image_system(2048), image_system(1024)
SINGLE = {"BM25": "bm25", "e5-small": "e5", "ColBERT": "colbert", "page image": IMAGE,
          "page image, 2048 pixels": LARGE, "page image, 1024 pixels": SMALL}
FUSED = {"BM25 + ColBERT": ["bm25", "colbert"], "text (3 methods)": ["bm25", "colbert", "e5"],
         "ColBERT + page image": ["colbert", IMAGE],
         "text + page image": ["bm25", "colbert", "e5", IMAGE],
         "text + page image, 2048 pixels": ["bm25", "colbert", "e5", LARGE],
         "text + page image, 1024 pixels": ["bm25", "colbert", "e5", SMALL]}
GATES = {"BM25, given text": "bm25_given", "ColBERT, given text": "colbert_given",
         "ColBERT, given text, 512 word pieces": "colbert512_given"}

COMPARED = [
    (("BM25 + ColBERT", "en"), ("ColBERT", "en")),
    (("text (3 methods)", "en"), ("ColBERT", "en")),
    (("text (3 methods)", "en"), ("BM25 + ColBERT", "en")),
    (("ColBERT + page image", "en"), ("ColBERT", "en")),
    (("text + page image", "en"), ("text (3 methods)", "en")),
    (("text + page image", "de_en"), ("text (3 methods)", "de_en")),
    (("page image, 2048 pixels", "en"), ("page image, 1024 pixels", "en")),
    (("text + page image, 2048 pixels", "en"), ("text + page image, 1024 pixels", "en")),
    (("BM25", "de"), ("BM25", "en")), (("BM25", "de_en"), ("BM25", "en")),
    (("ColBERT", "de"), ("ColBERT", "en")), (("ColBERT", "de_en"), ("ColBERT", "en")),
    (("e5-small", "de"), ("e5-small", "en")), (("e5-small", "de_en"), ("e5-small", "de")),
    (("text (3 methods)", "de_en"), ("text (3 methods)", "en"))]


def measure(scores: np.ndarray, questions: list[Question], pids: np.ndarray) -> dict[str, list[float]]:
    """One value per question."""
    values: dict[str, list[float]] = {"ndcg10": [], "recall5": [], "recall10": []}
    for row, q in zip(scores, questions):
        ranking = pids[np.argsort(-row, kind="stable")[:10]].tolist()
        relevance = {pid: label.relevance for pid, label in q.labels.items()}
        values["ndcg10"].append(ndcg(ranking, relevance))
        values["recall5"].append(recall(ranking, list(relevance), 5))
        values["recall10"].append(recall(ranking, list(relevance), 10))
    return values


def pages_found(scores: np.ndarray, questions: list[Question], pids: np.ndarray, text: bool,
                k: int = 10) -> list[float]:
    """Share of the labelled pages in the best k, only pages whose evidence is (not) in the text."""
    out = []
    for row, q in zip(scores, questions):
        some = [pid for pid, label in q.labels.items() if ("Text" in label.kinds) == text]
        if some:
            best = pids[np.argsort(-row, kind="stable")[:k]].tolist()
            out.append(recall(best, some, k))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=DATASETS)
    args = parser.parse_args()
    begin(args.name)
    questions = load_questions(args.name)
    pids = np.array([p.pid for p in load_pages(args.name)])
    have = {p.stem for p in (CACHE / args.name / "scores").glob("*.npy")}
    values: dict[str, dict[str, dict[str, list[float]]]] = {}
    seen: dict[str, dict[bool, list[float]]] = {}
    for label, parts in {**{k: [v] for k, v in (GATES | SINGLE).items()}, **FUSED}.items():
        for language in ("en", "de", "de_en"):
            read = [f"{p}.{language}" for p in parts]
            if not have.issuperset(read):
                continue
            tables = [table(args.name, *r.split(".")) for r in read]
            scores = tables[0] if len(tables) == 1 else fuse(tables)
            values.setdefault(label, {})[language] = measure(scores, questions, pids)
            if language == "en" and label not in GATES:
                seen[label] = {text: pages_found(scores, questions, pids, text) for text in (True, False)}
    out: dict = {"questions": len(questions), "pages": len(pids), "systems": {}, "differences": {}}
    members = {kind: [i for i, q in enumerate(questions) if question_has_kind(q, kind)] for kind in KINDS}
    out["questions by kind"] = {kind: len(rows) for kind, rows in members.items()}
    for label, languages in values.items():
        out["systems"][label] = {}
        for language, v in languages.items():
            row = {metric: spread(x) for metric, x in v.items()}
            row["by kind"] = {kind: {m: spread(np.array(v[m])[rows]) for m in ("ndcg10", "recall5")}
                              for kind, rows in members.items() if rows}
            out["systems"][label][language] = row
            print(f"{label:38s} {language:6s}", "  ".join(
                f"{m} {row[m][0]:.3f} [{row[m][1]:.3f}, {row[m][2]:.3f}]" for m in v))
    groups = {True: "evidence in the text", False: "evidence only in tables or pictures"}
    out["labelled pages in the best 10"] = {
        label: {groups[text]: spread(share) for text, share in v.items()} for label, v in seen.items()}
    for label, v in out["labelled pages in the best 10"].items():
        print(f"{label:38s} pages found: {v}")
    for text, name in groups.items():
        if "text + page image" in seen:
            gap = np.subtract(seen["text + page image"][text], seen["text (3 methods)"][text])
            out["differences"][f"pages found with the page image minus without, {name}"] = spread(gap)
            print(name, "gain by the page image", spread(gap))
    for a, b in COMPARED:
        if a[1] in values.get(a[0], {}) and b[1] in values.get(b[0], {}):
            gap = np.subtract(values[a[0]][a[1]]["ndcg10"], values[b[0]][b[1]]["ndcg10"])
            key = f"{a[0]} ({a[1]}) minus {b[0]} ({b[1]})"
            out["differences"][key] = spread(gap)
            print(f"{key:70s} {out['differences'][key]}")
    save(args.name, "retrieval", out)


if __name__ == "__main__":
    main()
