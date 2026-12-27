"""Writes a short answer from the evidence only (Qwen3.5-0.8B with llama.cpp on the processor).

The model gets a few numbered pieces of text and must name the piece behind every sentence. It may
also say NOT FOUND. Nothing it writes is trusted: check.py compares every sentence with its piece.
"""

import json
import os
import re
import shutil
import socket
import subprocess
import time
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .settings import DATA, MODEL_FILES, MODELS

NOT_FOUND = "NOT FOUND"
RULES = {
    "en": "You answer questions about documents. Use only the given text. Answer in one or two complete "
          "sentences and put the number of the text in brackets behind each sentence.",
    "de": "Du beantwortest Fragen zu Dokumenten. Benutze nur den gegebenen Text. Antworte auf Deutsch in "
          "einem oder zwei ganzen Sätzen und schreibe hinter jeden Satz die Nummer des Textes in Klammern.",
}
REFUSE = {
    "en": f" If the text does not answer the question, write {NOT_FOUND}.",
    "de": f" Wenn der Text die Frage nicht beantwortet, schreibe {NOT_FOUND}.",
}
# Sometimes the model refuses with a sentence of its own: "The text does not mention ..."
_TEXT = r"\b(?:texts?|texte|documents?|dokumente?|passages?|information|informationen)\b"
_TOLD = r"(?:information|mention|answer|details)\b"
_TOLD_DE = r"(?:antwort|auskunft|angaben?|information(?:en)?|hinweise?)\b"
_ABOUT = rf"^[^.]{{0,40}}?{_TEXT}"                          # the text itself is what the sentence is about
REFUSAL = re.compile("|".join((
    rf"{_ABOUT}[^.]{{0,60}}?\b(?:do|does|is|are|did)(?: not|n't)\b[^.]{{0,30}}?\b(?:contain|state|mention|"
    r"provide|specify|answer|say|include|give|describe|list|provided|given|stated|mentioned|specified)",
    rf"{_ABOUT}.*\bbut (?:it|they) (?:does|do) not (?:contain|mention|state|provide|specify)",
    rf"{_ABOUT}[^.]{{0,30}}?\b(?:contains?|provides?|gives?|offers?|includes?|has|have) no (?:\w+ )?{_TOLD}",
    rf"\bthere (?:is|are) no (?:\w+ )?{_TOLD}[^.]*{_TEXT}",
    r"\b(?:cannot|can not|can't|could not) be (?:answered\b|determined (?:from|based|with)\b)",
    rf"{_ABOUT}[^.]{{0,60}}?\b(?:nicht|kein|keine|keinen)\b[^.]{{0,70}}?(?:enthält|enthalten|erwähnt?|"
    r"genannt|nennt|angegeben|beantwortet|angaben?|information)",
    rf"{_ABOUT} (?:nennt|enthält|erwähnt|gibt|liefert|macht) kein",
    rf"{_ABOUT}[^.]*\bbeantwortet[^.]*\bnicht\b",
    rf"\bes gibt\b[^.]{{0,30}}?\bkeine?\b[^.]{{0,20}}?{_TOLD_DE}",
    r"\btext (?:steht|stehen) (?:\w+ ){0,4}nichts\b", r"\bnicht (?:beantworten|beantwortet werden)\b")), re.I)
NO_ANSWER = re.compile(r"\b(?:NOT[ _]FOUND|NICHT[ _]GEFUNDEN)\b")
# A full stop behind these does not end a sentence: 31. Dezember, approx. 25 Nm, T.O. 00-25-172
MONTHS = (r"(?:Januar|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember|"
          r"January|February|March|May|June|July|October|December)")
_SHORT = (r"approx|ca|fig|figs|abb|tab|para|paras|art|vs|bzw|st|dr|mr|mrs|incl|inkl|e\.g|i\.e|al|vol|sect?|"
          r"ch|gem|usw|ggf|evtl|mio|mrd|chap|kap|abs|zzgl|sog|jan|feb|apr|jun|jul|aug|sept?|okt|oct|nov|dez|dec")
_ORDINAL = r"(?:am|im|der|dem|den|das|die|des|zum|zur|vom|bis|ab|seit|jede[mnrs]?)\s\d{1,2}"
OPEN_END = re.compile(rf"(?:\b(?:{_SHORT})|(?<![\w\d])[a-zäöü]|\b{_ORDINAL})\.$", re.I)
BEFORE_NUMBER = re.compile(r"\b(?:no|nos|nr|nrn|max|min|p|pp|s)\.$", re.I)
LABELS = {"en": ("Text", "Question"), "de": ("Text", "Frage")}
# A small model follows an example much better than a rule. The example text is invented.
EXAMPLE = ("The oil filter must be changed every 500 flight hours. Used filters are kept for inspection.",
           "Tighten the filter housing to 25 Nm and secure it with wire.")
SHOWN = {
    "en": (("How tight must the filter housing be?", "The filter housing must be tightened to 25 Nm [2]."),
           ("Who invented the oil filter?", NOT_FOUND),
           ("What happens with used filters?", "Used filters are kept for inspection [1].")),
    "de": (("Wie fest muss das Filtergehäuse angezogen werden?",
            "Das Filtergehäuse muss mit 25 Nm angezogen werden [2]."),
           ("Wer hat den Ölfilter erfunden?", NOT_FOUND),
           ("Was passiert mit gebrauchten Filtern?",
            "Gebrauchte Filter werden für eine Untersuchung aufgehoben [1].")),
}


@dataclass
class Sentence:
    """One sentence of an answer with the numbers of the pieces it cites (counted from 1)."""

    text: str
    cites: list[int]


@dataclass
class Answer:
    raw: str
    found: bool
    sentences: list[Sentence] = field(default_factory=list)


def messages(question: str, pieces: Sequence[str], language: str = "en", longest: int = 900,
             may_refuse: bool = True) -> list[dict]:
    """The conversation that is sent to the model: rules, two invented examples, the real question.

    With `may_refuse` the second example shows a refusal, without it a second answer.
    """
    text_label, question_label = LABELS[language]

    def ask(texts: Sequence[str], text: str) -> dict:
        listed = "\n\n".join(f"[{i}] {t[:longest].strip()}" for i, t in enumerate(texts, 1))
        return {"role": "user", "content": f"{text_label}:\n{listed}\n\n{question_label}: {text}"}
    out = [{"role": "system", "content": RULES[language] + (REFUSE[language] if may_refuse else "")}]
    first, refusal, second = SHOWN[language]
    for shown, reply in (first, refusal if may_refuse else second):
        out += [ask(EXAMPLE, shown), {"role": "assistant", "content": reply}]
    return [*out, ask(pieces, question)]


def sentences_of(text: str) -> list[str]:
    """Cuts a text at the ends of its sentences, but not behind abbreviations, dates and list numbers."""
    out: list[str] = []
    for line in text.splitlines():
        line = re.sub(rf"^\s*(?:\d{{1,2}}[.)](?!\s*{MONTHS})|[-*•])\s+", "", line)
        going_on = False
        for part in re.split(r"(?<=[.!?])\s+(?=[A-ZÄÖÜ0-9\"„(])", line):
            if going_on:
                out[-1] += " " + part
            elif part.strip():
                out.append(part.strip())
            behind = line[line.find(part) + len(part):].lstrip()
            going_on = bool(out) and bool(
                OPEN_END.search(part) or (BEFORE_NUMBER.search(part) and behind[:1].isdigit())
                or (re.search(r"\d\.$", part) and re.match(MONTHS, behind)))
    return out


def parse(raw: str, pieces: int) -> Answer:
    """Cuts the text of the model into sentences with their citations.

    A citation belongs to the sentence before it: "It is 25 Nm [2]." and "It is 25 Nm. [2]" mean the
    same. Numbers that do not exist are dropped, so that the sentence counts as not proven. A sentence
    that only says that nothing was found is no part of an answer.
    """
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    if not text or NO_ANSWER.search(text) or re.match(r"\W*(not found|nicht gefunden)", text, re.I):
        return Answer(raw, False)
    text = re.sub(r"\s*([.!?])[^\S\n]*((?:\[\d+(?:\s*,\s*\d+)*\][^\S\n]*)+)", r" \2\1 ", text)
    out: list[Sentence] = []
    for part in sentences_of(text):
        cites = [int(n) for group in re.findall(r"\[([\d,\s]+)\]", part) for n in re.findall(r"\d+", group)]
        plain = re.sub(r"\s*\[[\d,\s]+\]", "", part).strip()
        if re.search(r"\w", plain):
            out.append(Sentence(plain, sorted({c for c in cites if 1 <= c <= pieces})))
        elif out:
            out[-1].cites = sorted({*out[-1].cites, *(c for c in cites if 1 <= c <= pieces)})
    if not out or REFUSAL.search(out[0].text):
        return Answer(raw, False)
    out = [s for s in out if not REFUSAL.search(s.text)]
    return Answer(raw, True, out)


def server_program() -> Path:
    """llama-server: named in LLAMA_SERVER, installed on the computer or fetched by download.py."""
    named = os.environ.get("LLAMA_SERVER") or shutil.which("llama-server")
    if named:
        return Path(named)
    for path in sorted((DATA / "llama.cpp").rglob("llama-server*")):
        if path.suffix in ("", ".exe"):
            return path
    raise FileNotFoundError("llama-server was not found; see the README, section 'Run it yourself'")


class Writer:
    """Starts llama-server as a child process and stops it at the end (use it with `with`)."""

    def __init__(self, threads: int = 4, context: int = 4096, model: Path | None = None):
        spec = MODEL_FILES["answer"]
        self.model = model or MODELS / spec.folder / spec.files[0]
        with socket.socket() as s:                                 # a free port
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.command = [str(server_program()), "-m", str(self.model), "--host", "127.0.0.1", "--port",
                        str(self.port), "-c", str(context), "-t", str(threads), "-np", "1", "--no-webui",
                        "--jinja", "--reasoning-budget", "0",
                        "--cache-ram", "0", "--ctx-checkpoints", "0"]        # do not keep earlier questions
        self.process: subprocess.Popen | None = None

    def __enter__(self) -> "Writer":
        self.process = subprocess.Popen(self.command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            self.wait()
        except BaseException:                                      # never leave the program behind
            self.__exit__()
            raise
        return self

    def wait(self) -> None:
        """Until the model is loaded."""
        for _ in range(240):
            if self.process.poll() is not None:
                raise RuntimeError(f"llama-server stopped with code {self.process.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except OSError:
                time.sleep(0.5)
        raise RuntimeError("llama-server did not start in two minutes")

    def __exit__(self, *_) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(10)
            except subprocess.TimeoutExpired:
                self.process.kill()

    def ask(self, question: str, pieces: Sequence[str], language: str = "en", longest: int = 110,
            may_refuse: bool = True) -> Answer:
        """Always the most probable word (temperature 0) and nothing kept from earlier questions, so that
        the same input gives the same answer.
        """
        if self.process and self.process.poll() is not None:       # it was ended, for example without memory
            self.__enter__()
        talk = messages(question, pieces, language, may_refuse=may_refuse)
        body = {"messages": talk, "temperature": 0, "max_tokens": longest, "seed": 0,
                "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                                         json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=300) as r:
            text = json.load(r)["choices"][0]["message"]["content"] or ""
        return parse(text, len(pieces))
