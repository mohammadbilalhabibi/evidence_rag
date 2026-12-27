"""Checks an answer against its evidence, sentence by sentence, without a paid judge.

1. Does the sentence cite a piece at all?
2. Does every number of the sentence occur in the cited pieces, and does no unit speak against it?
   Numbers in words count from two to twelve and in tens; "one" is mostly not meant as a number.
3. Does a small network (trained on "does A follow from B?") agree that the piece supports it?
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .answer import Sentence
from .language import ENGLISH, GERMAN
from .settings import MODEL_FILES, MODELS

# words that end a phrase: "25 in 2023" names nothing that is counted
SMALL = GERMAN | ENGLISH | {"per", "versus", "vs", "respectively", "compared", "in"}
_GAP = " \u00a0\u202f\u2009"                      # blanks inside a number; a line break is never one
NUMBER = re.compile(rf"(?:(?:(?<=[\s(])|^)[-+\u2212])?(?<![A-Za-z_.,\d])"
                    rf"(?:(?:\d{{1,3}}(?:[.,{_GAP}]\d{{3}})+(?!\d)|\d+)(?:[.,]\d+)?|(?<![\w.,])\.\d+)")
# Names of parts such as AN6, M10 or T56: the whole name must stand in the evidence
CODE = re.compile(r"(?<![\w-])[A-Za-z]+-?\d\w*(?:-\d\w*)*")
SCALES = {"thousand": "thousand tausend", "million": "million millions millionen mio",
          "billion": "billion billions milliarde milliarden mrd bn",
          "trillion": "trillion trillions billionen"}
UNITS = {
    "percent": "% percent per_cent prozent",
    "points": "pp pps percentage_point percentage_points point points prozentpunkt prozentpunkte "
              "prozentpunkten punkt punkte punkten",
    "euro": "eur euro euros €", "dollar": "$ usd us_dollar us_dollars dollar dollars us-dollar",
    "psi": "psi psig", "bar": "bar bars", "pascal": "pa", "kilopascal": "kpa", "megapascal": "mpa",
    "newton metre": "Nm N·m newton_metre newton_metres newton_meters newtonmeter newtonmetern",
    "millivolt": "mV", "volt": "V volt volts vdc vac", "kilovolt": "kV kilovolt kilovolts",
    "milliampere": "mA", "ampere": "A amp amps ampere amperes", "ohm": "ohm ohms Ω", "hertz": "hz hertz",
    "watt": "W watt watts", "kilowatt": "kW kilowatt kilowatts", "megawatt": "MW megawatt megawatts",
    "kilowatt hour": "kWh kilowatt_hours kilowattstunden", "megawatt hour": "MWh megawattstunden",
    "terawatt hour": "TWh terawattstunden", "gigawatt hour": "GWh gigawattstunden",
    "square metre": "m² square_metres square_metre square_meters quadratmeter quadratmetern",
    "square foot": "sq_ft square_feet square_foot quadratfuß", "square inch": "square_inch square_inches",
    "cubic metre": "m³ cubic_metres cubic_metre cubic_meters kubikmeter kubikmetern",
    "cubic foot": "cubic_feet cubic_foot kubikfuß", "cubic inch": "cubic_inch cubic_inches",
    "inch": "inch inches in. zoll", "foot": "ft foot feet fuß", "mile": "mile miles meile meilen",
    "nautical mile": "nautical_mile nautical_miles seemeile seemeilen",
    "millimetre": "mm millimetre millimetres millimeter millimeters millimetern",
    "centimetre": "cm centimetre centimetres centimeter centimeters zentimeter zentimetern",
    "metre": "m metre metres meter meters metern",
    "kilometre": "km kilometre kilometres kilometer kilometers kilometern",
    "ounce": "oz ounce ounces unze unzen", "pound": "lb lbs pound pounds pfund",
    "gram": "gram grams gramm", "kilogram": "kg kilogram kilograms kilogramm",
    "tonne": "tonne tonnes ton tons tonnen", "gallon": "gallon gallons gal gallone gallonen",
    "litre": "litre litres liter liters litern", "quart": "quart quarts qt",
    "second": "second seconds sec sekunde sekunden", "minute": "minute minutes min minuten",
    "hour": "h hour hours hr hrs stunde stunden", "day": "day days tag tage tagen",
    "week": "week weeks woche wochen", "month": "month months monat monate monaten",
    "year": "year years jahr jahre jahren", "knot": "knot knots kts kt knoten", "rpm": "rpm",
}
_POUND = r"\.?[\s-]?(?:lbs?|pounds?|pfund)\b\.?"
_DEGREE = r"(?:°|º|degrees?|deg\.?|grad)"
SPELLINGS = (                                              # units with too many spellings for a list
    ("inch pound", rf"(?:(?:in|inch|inches|zoll){_POUND}|(?:lbs?\.?|pounds?)[\s·-]?in(?:ch(?:es)?)?\b)"),
    ("foot pound", rf"(?:(?:ft|foot|feet|fuß){_POUND}|(?:lbs?\.?|pounds?)[\s·-]?(?:ft|foot|feet)\b)"),
    ("degree fahrenheit", rf"{_DEGREE}\s?(?:f|fahrenheit)\b"),
    ("degree celsius", rf"{_DEGREE}\s?(?:c|celsius)\b"), ("degree", _DEGREE))
WORDS = {word: float(value) for value, words in {
    2: "two zwei", 3: "three drei", 4: "four vier", 5: "five fünf", 6: "six sechs", 7: "seven sieben",
    8: "eight acht", 9: "nine neun", 10: "ten zehn", 11: "eleven elf", 12: "twelve zwölf",
    20: "twenty zwanzig", 30: "thirty dreißig", 40: "forty vierzig", 50: "fifty fünfzig",
    60: "sixty sechzig", 70: "seventy siebzig", 80: "eighty achtzig", 90: "ninety neunzig"}.items()
    for word in words.split()}


def _names(table: dict[str, str]) -> dict[str, str]:
    return {alias.replace("_", " "): name for name, aliases in table.items() for alias in aliases.split()}


def _behind(names: dict[str, str]) -> str:
    """Pattern for one of the names; short names with capital letters must be written exactly so."""
    ordered = sorted(names, key=len, reverse=True)
    exact = "|".join(re.escape(n) for n in ordered if n != n.lower())
    free = "|".join(re.escape(n) for n in ordered if n == n.lower())
    return (rf"(?:({exact})|((?i:{free})))" if exact else rf"()((?i:{free}))") + r"(?!\w)"


UNIT, SCALE = _names(UNITS), _names(SCALES)
_SPACE = rf"[{_GAP}\t]*-?"                               # never from the next line
SPELLED = [(name, re.compile(rf"{_SPACE}(?:{pattern})(?!\w)", re.I)) for name, pattern in SPELLINGS]
BEHIND, SCALED = re.compile(_SPACE + _behind(UNIT)), re.compile(_SPACE + _behind(SCALE) + r"\.?")
BEFORE = re.compile(r"(€|\$|eur|usd)\s*$", re.I)
NEXT = re.compile(rf"[{_GAP}-]{{1,2}}([^\W\d_]{{2,}})")          # the next word in the same phrase
NUMBER_WORD = re.compile(rf"\b(?:{'|'.join(WORDS)})\b", re.I)
# "500 flight hours": a unit may stand a little later. These names have other meanings there.
_NEVER_LATER = {"in.", "min", "sec", "second", "point", "points", "bar", "bars", "foot", "ton", "tons"}
_ENDINGS = ("stunde", "stunden", "minuten", "sekunden", "wochen", "monate", "monaten", "jahre", "jahren")
_SHARES = ("percent", "points", "euro", "dollar")          # units that never count things


@dataclass(frozen=True)
class Quantity:
    """A number with its unit, both in a standard form."""

    value: float
    unit: str | None = None
    scale: str | None = None                               # thousand, million, billion
    thing: str = field(default="", compare=False)          # what is counted, if it is not a unit
    also: float | None = field(default=None, compare=False)        # second way to read "1.250"

    def fits(self, other: "Quantity") -> bool:
        """Can both mean the same? A number that stands alone, as in a table, fits every unit."""
        mine, others = {self.value, self.also} - {None}, {other.value, other.also} - {None}
        if not any(abs(a - b) <= 1e-9 * max(1.0, abs(a)) for a in mine for b in others):
            return False
        if self.unit and other.unit and self.unit != other.unit:
            short = min(self.unit, other.unit, key=len)
            if not (short == "degree" and self.unit.startswith("degree") and other.unit.startswith("degree")):
                return False
        for one, two in ((self, other), (other, self)):
            if one.unit in _SHARES and not two.unit and two.thing:           # 25 % is not 25 countries
                return False
            if one.scale != two.scale and (two.scale or two.unit or two.thing) and one.scale:
                return False                                                 # 5 million is not 5 euros
        return True


def value_of(text: str) -> float:
    """1,234.5 and 1.234,5 and 1 234.5 are the same number; 2.5 and 2,5 as well."""
    text = re.sub(rf"[{_GAP}]", "", text)
    last = max(text.rfind("."), text.rfind(","))
    if last >= 0:
        behind = len(text) - last - 1
        other = "," if text[last] == "." else "."
        if behind == 3 and text.count(text[last]) >= 1 and other not in text \
                and not text.lstrip("-+").startswith(("0", ".")):
            text = text.replace(text[last], "")                    # thousands: 12,500
        else:
            text = text[:last].replace(",", "").replace(".", "") + "." + text[last + 1:]
    return float(text)


def unit_behind(text: str, at: int) -> tuple[str | None, str | None, str]:
    """Unit, scale and counted thing directly behind a number that ends at `at`."""
    found = SCALED.match(text, at)
    scale = SCALE[found.group(2).lower()] if found else None
    at = found.end() if found else at
    for name, pattern in SPELLED:
        if pattern.match(text, at):
            return name, scale, ""
    if found := BEHIND.match(text, at):
        return UNIT[found.group(1) or found.group(2).lower()], scale, ""
    thing = ""
    for _ in range(3):                                     # 500 flight hours, 30 Betriebsstunden
        found = NEXT.match(text, at)
        if not found or found.group(1).lower() in SMALL:
            break
        word, at = found.group(1), found.end()
        low = word.lower()
        if low in UNIT and low not in _NEVER_LATER:
            return UNIT[low], scale, ""
        if endings := [n for n in _ENDINGS if low.endswith(n)]:
            return UNIT[max(endings, key=len)], scale, ""
        thing = thing or word
    return None, scale, thing


def quantities(text: str, evidence: bool = False) -> list[Quantity]:
    """All numbers of a text with the unit that stands behind them (or before: EUR 5).

    In the evidence every possible reading counts: "80 100" may be one number or two, "1.250" may be
    1250 or 1.25, and a word with a capital letter behind a number usually starts the next entry.
    """
    out = []
    for match in NUMBER.finditer(text):
        written = match.group().replace("\u2212", "-")
        unit, scale, thing = unit_behind(text, match.end())
        if money := BEFORE.search(text[:match.start()]):
            unit, thing = unit if unit and unit != "metre" else UNIT[money.group(1).lower()], ""
        if evidence and thing[:1].isupper():
            thing = ""
        single = evidence and re.fullmatch(r"[-+]?[1-9]\d{0,2}[.,]\d{3}", written)
        also = float(written.replace(",", ".")) if single else None
        out.append(Quantity(value_of(written), unit, scale, thing, also))
        parts = re.split(rf"[{_GAP}]", written)
        if evidence and len(parts) > 1:
            out += [Quantity(value_of(p)) for p in parts[:-1]]
            out.append(Quantity(value_of(parts[-1]), unit, scale, thing))
    for match in NUMBER_WORD.finditer(text):
        unit, scale, thing = unit_behind(text, match.end())
        out.append(Quantity(WORDS[match.group().lower()], unit, scale, thing))
    return out


def numbers_supported(sentence: str, evidence: str) -> bool:
    """Every number of the sentence occurs in the evidence, and no unit speaks against it.

    The same holds for every name with a number in it, however its parts are joined (EU-27, EU27).
    """
    have, joined = quantities(evidence, evidence=True), re.sub(r"[\s-]", "", evidence).lower()
    if any(code.replace("-", "").lower() not in joined for code in CODE.findall(sentence)):
        return False
    return all(any(wanted.fits(q) for q in have) for wanted in quantities(sentence))


class SupportModel:
    """mDeBERTa trained for natural language inference in 27 languages, with its full weights."""

    def __init__(self, folder: Path | None = None, threads: int = 4):
        import torch
        from tokenizers import Tokenizer
        from transformers import AutoModelForSequenceClassification

        folder = folder or MODELS / MODEL_FILES["support"].folder
        torch.set_num_threads(threads)
        self.model = AutoModelForSequenceClassification.from_pretrained(folder, dtype=torch.float16).eval()
        # The table of 250,000 word pieces stays in 16 bits: 0.7 instead of 1.1 GB of memory
        table = self.model.deberta.embeddings.word_embeddings
        for part in self.model.modules():
            if part is not table:
                for weight in part.parameters(recurse=False):
                    weight.data = weight.data.float()
        table.register_forward_hook(lambda _, __, out: out.float())
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(512, strategy="only_first")

    def support(self, evidence: str, sentence: str) -> float:
        """Probability that the sentence follows from the evidence."""
        import torch

        coded = self.tokenizer.encode(evidence, sentence)
        with torch.inference_mode():
            logits = self.model(input_ids=torch.tensor([coded.ids]),
                                attention_mask=torch.tensor([coded.attention_mask])).logits[0]
        return float(logits.softmax(0)[0])                         # order: entailment, neutral, contradiction


@dataclass
class Verdict:
    """Result of the automatic checks for one sentence."""

    cited: bool
    numbers: bool
    support: float | None


def check(sentence: Sentence, pieces: Sequence[str], model: SupportModel | None = None) -> Verdict:
    evidence = "\n".join(pieces[c - 1] for c in sentence.cites)
    if not evidence:
        return Verdict(False, False, 0.0 if model else None)
    return Verdict(True, numbers_supported(sentence.text, evidence),
                   model.support(evidence, sentence.text) if model else None)
