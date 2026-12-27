"""Fills the tables of the README and of two pages in docs/ from the files in results/: no number is typed.

    python -m experiments.report            # writes the tables
    python -m experiments.report --check    # stops with an error if texts and results differ (used in CI)

A table stands between <!-- TABLE:name --> and <!-- END -->, a single number in the text between
<!-- N:name --> and <!-- /N -->.
"""

import argparse
import json
import re
import sys
from collections.abc import Callable, Iterable

from evidence_rag.settings import PROJECT, RESULTS

from .hiding import title

README = PROJECT / "README.md"
TEXTS = (README, *(PROJECT / "docs" / f"{name}.md" for name in ("questions_by_a_language_model",
                                                                "all_numbers_again")))
DOMAINS = {"industrial": "aircraft manuals (final test)", "hr": "EU reports (tuning)"}
LANGUAGES = {"en": "English", "de_en": "German"}
PROMPTS = {"may say not found": "", "must answer": "_always"}      # ends of the result file names
METHODS = {"BM25": "words only (BM25)", "e5-small": "one vector per passage (e5-small)",
           "ColBERT": "one vector per word piece (ColBERT)",
           "text (3 methods)": "**the three text methods together**",
           "page image": "picture of the page only (1,024 pixels)",
           "text + page image": "**text and picture together** (1,024 pixels)"}
# A known gap, found after the final test: this file is the checklist TO 00-25-172CL-2 of the manual, but its
# file name does not say so, and experiments.hiding compares file names. It counted as a document of its own.
MISSED, ITS_MANUAL = "AFD-091005-056", "TO_00-25-172"


def relative_visible(documents: Iterable[str]) -> bool:
    """Topic missing: did a relative of these documents stay visible? They are the ones with the answer."""
    found = {doc == MISSED for doc in documents if doc == MISSED or title(doc) == ITS_MANUAL}
    return len(found) == 1                                         # with labels in both, both were hidden


def load(name: str) -> dict:
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def percent(value: list[float] | float | None, interval: bool = False) -> str:
    """0.4321 -> 43, with its interval 43 (38 to 48)."""
    if value is None:
        return "–"
    if isinstance(value, (int, float)):
        return f"{100 * value:.0f}"
    text = f"{100 * value[0]:.0f}"
    return f"{text} ({100 * value[1]:.0f} to {100 * value[2]:.0f})" if interval else text


def decimal(value: list[float] | None, interval: bool = True) -> str:
    if value is None:
        return "–"
    return f"{value[0]:.2f} ({value[1]:.2f} to {value[2]:.2f})" if interval else f"{value[0]:.2f}"


def points(value: list[float]) -> str:
    """A difference in points of 100, with its interval; -0.04 is written as +0.0."""
    now, low, high = (f"{round(100 * v, 1) + 0.0:+.1f}" for v in value)
    return f"{now} ({low} to {high})"


def rows(head: list[str], body: list[list[str]]) -> str:
    """A Markdown table; all columns except the first are centred."""
    lines = [head, ["---", *[":-:"] * (len(head) - 1)], *body]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def final(name: str, part: str) -> dict:
    """A result of the final system, which was named in results/frozen.json before the final test."""
    return load(f"{name}_{part}{'_pictures' * (load('frozen').get('final system') == 'text and pictures')}")


def outcomes(name: str) -> dict:
    return final(name, "outcomes")


def table_ends() -> str:
    """How 100 questions end in the final system."""
    body = []
    for name, domain in DOMAINS.items():
        for language, asked in LANGUAGES.items():
            ends = outcomes(name)["languages"][language]["methods"]["judge"]["ends"]
            whole = ends["complete"]
            body.append([f"{domain}, {asked}", *(percent(whole[k]) for k in (
                "right place", "wrong place", "not found")), percent(whole["right among the answers"], True),
                percent(ends["topic missing"]["wrong place"]), percent(ends["proof missing"]["wrong place"])])
    return rows(["of 100 questions", "right place", "wrong place", "“not found”",
                 "right place, % of the given answers", "wrong answers if the topic is missing",
                 "wrong answers if only the proof is missing"], body)


def table_authors() -> str:
    """Questions of people and of a language model, step by step (computed after the final test)."""
    steps = load("details")["by author"]
    groups = [(name, who) for name in DOMAINS for who in ("people", "a language model")]
    labels = {"right document": "the first page is in a right document",
              "labelled page": "the first page is a page that people marked",
              "right box on a labelled page": "if so: the box is right",
              "right place": "**right place**", "wrong place": "wrong place", "not found": "“not found”",
              "right among the answers": "right place, % of the given answers"}
    body = [["number of questions", *(str(steps[n]["steps"]["en"][w]["questions"]) for n, w in groups)]]
    body += [[label, *(percent(steps[n]["steps"]["en"][w][key], True) for n, w in groups)]
             for key, label in labels.items()]
    return rows(["English questions, %", *(f"{DOMAINS[n]}: written by {w}" for n, w in groups)], body)


def table_refusal() -> str:
    """The trained judge against single scores; the last row was computed after the final test."""
    body, results = [], {name: dict(outcomes(name)["languages"]["en"]["methods"]) for name in DOMAINS}
    for name, methods in results.items():
        methods["joined rank of the three methods (computed after the final test)"] = (
            load("details")["joined rank alone"][name]["en"])
    for method in results["hr"]:
        line = ["**judge with all signals**" if method == "judge" else method]
        for name in DOMAINS:
            m = results[name][method]
            missing = "topic missing", "proof missing"
            line.append(" / ".join(decimal(m["AUROC"][level], False) for level in missing))
            whole = m["ends"]["complete"]
            line.append(" / ".join(percent(whole[k]) for k in ("right place", "wrong place", "not found")))
            line.append(" / ".join(percent(m["ends"][level]["wrong place"]) for level in missing))
        body.append(line)
    return rows(["English questions: confidence", *(f"{d}: {c}" for d in DOMAINS.values() for c in (
        "AUROC, topic / proof missing", "right / wrong / not found",
        "wrong answers, topic / proof missing"))], body)


def table_search() -> str:
    """NDCG@10 of every method and language."""
    results = {name: load(f"{name}_retrieval")["systems"] for name in DOMAINS}
    body = []
    for method, label in METHODS.items():
        if any(method in r for r in results.values()):
            body.append([label, *(percent(results[name].get(method, {}).get(language, {}).get("ndcg10"))
                                  for name in DOMAINS for language in ("en", "de", "de_en"))])
    return rows(["NDCG@10 x 100", *(f"{d}: {c}" for d in DOMAINS.values() for c in (
        "English", "German as it is", "German, translated"))], body)


def table_pages() -> str:
    """What the picture adds where the text is not enough."""
    results = {name: load(f"{name}_retrieval")["labelled pages in the best 10"] for name in DOMAINS}
    groups = ("evidence in the text", "evidence only in tables or pictures")
    body = [[label, *(percent(results[name].get(method, {}).get(group), True)
                      for name in DOMAINS for group in groups)]
            for method, label in METHODS.items() if any(method in r for r in results.values())]
    head = [f"{domain}: {group}" for domain in DOMAINS.values() for group in groups]
    return rows(["English questions: labelled pages among the best 10, %", *head], body)


BOXES = {"whole page": "the whole page", "all text and figures": "all text and figures of the page",
         "best unit by BM25": "best paragraph by words (BM25)",
         "best unit by ColBERT": "best paragraph by ColBERT",
         "best unit by heat map": "best paragraph by the heat map of the picture",
         "scorer without the question": "my marker without the question (layout only)",
         "trained scorer": "**my marker**"}


def table_boxes() -> str:
    """Agreement of the boxes with the boxes of people."""
    results = {name: final(name, "boxes") for name in DOMAINS}
    for name, result in results.items():                           # the heat map needs the pictures
        extra = load(f"{name}_boxes_pictures").get("methods", {})
        result["methods"] = {k: extra[k] for k in extra if "heat map" in k} | result["methods"]
    body = [[label, *(decimal(results[name]["methods"].get(method, {}).get("f1")) for name in DOMAINS)]
            for method, label in BOXES.items() if any(method in r["methods"] for r in results.values())]
    pairs = [results[name]["two people"] for name in DOMAINS]
    same = "f1 on pages marked by two people"
    body.append(["my marker, only pages with two people, against one person at a time",
                 *(decimal(results[name]["methods"]["trained scorer"].get(same)) for name in DOMAINS)])
    body.append(["one person against another, the same pages",
                 *(f"{decimal(p.get('f1'))}, {p['pages']} pages" for p in pairs)])
    return rows(["English questions: area F1 on a page that is known to be right", *DOMAINS.values()], body)


def table_answers() -> str:
    """The short answers with the chosen prompt, and how well the language model refuses by itself."""
    tag = PROMPTS[load("hr_compare")["decisions"]["3 prompt"]["chosen"]]
    columns = [(name, language) for name in DOMAINS for language in LANGUAGES]
    chosen = [final(name, f"answers_{language}{tag}") for name, language in columns]
    told = [final(name, f"answers_{language}") for name, language in columns]

    def shown(result: dict, case: str) -> str:
        share, replies = result["questions with a proven sentence"][case], result["checks"][case]["questions"]
        return f"{round(share[0] * result['questions'])} of {replies}"

    def share(results: list[dict], part: str, case: str) -> list[str]:
        return [percent(r[part][case], True) for r in results]
    body = [["questions asked in each of the three cases", *(str(r["questions"]) for r in chosen)]]
    body += [[f"replies that got a proven sentence: {label}", *(shown(r, case) for r in chosen)]
             for label, case in (("everything is there", "complete"),
                                 ("the topic is missing", "topic missing"),
                                 ("only the proof is missing", "proof missing"))]
    body += [[f"sentences: {label}, %", *(percent(r["checks"]["complete"].get(check), True) for r in chosen)]
             for label, check in (("source is named", "names its source"),
                                  ("numbers are in the source", "numbers are in the source"),
                                  ("second network agrees", "support model agrees"),
                                  ("source is on a page that people marked", "source is on a labelled page"),
                                  ("source is in a box of people", "source is inside a human box"))]
    body += [[f"language model, told to refuse, says “not found”: {label}, %",
              *share(told, "the model says not found", case)]
             for label, case in (("everything is there", "complete"), ("topic missing", "topic missing"),
                                 ("only the proof is missing", "proof missing"),
                                 ("it gets the marked places of a right page", "right page"))]
    body += [[f"my judge, the same questions: {label}, %", *share(told, "the judge says not found", case)]
             for label, case in (("everything is there", "complete"), ("topic missing", "topic missing"),
                                 ("only the proof is missing", "proof missing"))]
    return rows(["", *(f"{DOMAINS[name]}, {LANGUAGES[language]}" for name, language in columns)], body)


def table_picture() -> str:
    """The whole system with and without the pictures of the pages."""
    body = []
    for name, domain in DOMAINS.items():
        places = load(f"{name}_compare")["right places"]
        body += [[f"{domain}, {asked}", percent(places[key]["text"], True),
                  percent(places[key]["text and pictures"], True), points(places[key]["difference"])]
                 for key, asked in (("en", "English"), ("de_en", "German"), ("both", "both"))]
    return rows(["right places, of 100 questions", "text (final system)", "text and pictures",
                 "difference"], body)


def table_checker() -> str:
    """How well the automatic checks tell a right source from a wrong one."""
    data = load("hr_support")
    pairs = data.get("simple pairs")
    if not pairs:
        return "Not measured yet: `python -m experiments.support hr` fills this table."
    body = [[label, percent(data[f"{key}, right source"], True), percent(data[f"{key}, wrong source"], True)]
            for label, key in (("the network agrees", "support model agrees"),
                               ("all numbers are in the source", "numbers are in the source"),
                               ("both", "both checks"))]
    body.append(["30 simple invented pairs: the network agrees",
                 f"{pairs['follow, accepted']} of {pairs['follow']}",
                 f"{pairs['do not follow, accepted']} of {pairs['do not follow']}"])
    return rows([f"{data['sentences']} sentences of the reference answers, % accepted",
                 "right source (should be high)", "wrong source (should be low)"], body)


def table_speed() -> str:
    """Seconds per step: the middle question and, in brackets, what 95 of 100 questions stay below."""
    data = load("speed")
    if not data:
        return "Not measured yet: `python -m experiments.speed` fills this table."
    names = [name for name in DOMAINS if name in data]
    steps = [("read the question (English)", "read an English question"),
             ("read the question (German)", "translate and read a German question"),
             ("search", "search all pages"), ("judge and mark", "mark the place and judge"),
             ("page and marks, together", "**until the page is there**"),
             ("write and check", "write a short answer and check it")]
    body = [[label, *(f"{v['median']:.2f} ({v['p95']:.2f})" if (v := data[name]["steps"].get(step)) else "-"
                      for name in names)] for step, label in steps]
    memory = [data[name]["memory, GB"] for name in names]
    body.append(["memory that the programs asked for, GB",
                 *(f"{m.get('asked for', m['in memory']):.1f}" for m in memory)])
    heads = [f"{DOMAINS[n].split(' (')[0]}, {data[n]['pages']:,} pages"
             + ("" if data[n]["short answers"] else ", without short answers") for n in names]
    return rows(["seconds: half of the questions are faster (95 of 100 are faster)", *heads], body)


def text_review() -> str:
    """The check by a person, or the honest note that it is still open."""
    data = load("review")
    if not data:
        return ("**Still open:** nobody has read the answers yet. The automatic checks above are only as "
                "good as the programs behind them. `python -m experiments.review build` makes a page with "
                "40 answers and 40 remaining pages for a person; `count` and then "
                "`python -m experiments.report` write the agreement here.")
    lines = [f"I read {data['answers read']} answers ({DOMAINS[data['answers from']]}) and "
             f"{data['pages read']} best remaining pages ({DOMAINS[data['pages from']]}, case “only the "
             "proof is missing”) without seeing what the program thinks:", ""]
    lines += [f"- {label}: {percent(v, True)} %" if isinstance(v, list) else f"- {label}: {v}"
              for label, v in data.items() if "read" not in label and "from" not in label]
    return "\n".join(lines)


TABLES: dict[str, Callable[[], str]] = {
    "ends": table_ends, "refusal": table_refusal, "search": table_search, "pages": table_pages,
    "boxes": table_boxes, "answers": table_answers, "checker": table_checker, "speed": table_speed,
    "review": text_review, "picture": table_picture, "authors": table_authors}


def number(path: str) -> str:
    """A single number of a result file: file/key/key ... with an optional format, e.g. hr_boxes/pages|int."""
    path, _, form = path.partition("|")
    file, *keys = path.split("/")
    name, final_system, part = file.partition("_final")            # hr_final, hr_final_boxes
    value = final(name, part.lstrip("_") or "outcomes") if final_system else load(file)
    for key in keys:
        value = value[int(key)] if isinstance(value, list) else value[key]
    if form == "int":
        return f"{value:,}"
    if form == "seconds":                                          # also for other plain measures
        return f"{value:.1f}"
    if form == "points":
        return points(value)
    if form == "one":
        return f"{100 * value[0]:.1f}"
    if form == "of":                                               # [39, 96]
        return f"{value[0]} of {value[1]}"
    if form == "range":
        return f"{100 * value[1]:.0f} to {100 * value[2]:.0f}"
    if form == "plain":                                            # a gain without its sign
        return f"{value[0]:.2f} ({value[1]:.2f} to {value[2]:.2f})"
    if form == "rest":                                             # what is missing to 100 %
        return percent([1 - value[0], 1 - value[2], 1 - value[1]], True)
    if form == "signed":
        return f"{value[0]:+.2f} ({value[1]:+.2f} to {value[2]:+.2f})"
    if form == "decimal":
        return decimal(value, False)
    if form == "interval":
        return percent(value, True)
    return percent(value)


def filled(text: str) -> str:
    """The README with all tables and numbers taken from the result files."""
    text = re.sub(r"(<!-- TABLE:(\w+) -->\n).*?(<!-- END -->)",
                  lambda m: f"{m[1]}{TABLES[m[2]]()}\n{m[3]}", text, flags=re.S)
    return re.sub(r"(<!-- N:([^>]+?) -->).*?(<!-- /N -->)", lambda m: f"{m[1]}{number(m[2])}{m[3]}", text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for path in TEXTS:
        now = path.read_text(encoding="utf-8")
        new = filled(now)
        if args.check:
            if new != now:
                sys.exit(f"{path.name} does not match results/: run python -m experiments.report")
            print(f"{path.name} and results match")
        elif new != now:
            path.write_text(new, encoding="utf-8", newline="\n")
            print(f"{path.name} updated")


if __name__ == "__main__":
    main()
