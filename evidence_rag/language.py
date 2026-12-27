"""Is a question German or English? Counts small words; no model is needed for two languages."""

import re

GERMAN = frozenset(
    "ab als am an auch auf aus bei beim bis da dass dem den der des die dies diese dieser dieses durch "
    "ein eine einem einen einer eines es für gegen gibt haben hat ich ihre im ist kann können man mit "
    "muss müssen nach nicht nur ob oder ohne pro sein seit sich sie sind sollte um und unter vom von vor "
    "wann warum was welche welchem welchen welcher welches wenn wer werden wie wieso wird wo wofür womit "
    "worden wurde wurden zu zum zur zwischen über".split())
ENGLISH = frozenset(
    "a about after an and are as at be before by can did do does for from had has have how if into is it "
    "many much must not of on or should than that the their there these they this to was were what when "
    "where which who why will with".split())
ENDINGS = ("ung", "ungen", "keit", "heit", "schaft", "lich")      # of long German words


def language_of(text: str) -> str:
    """de or en; without any hint it is en. "in" and "so" exist in both languages and do not count.

    Letters with dots and ß count as German.
    """
    words = re.findall(r"\w+", text.lower())
    german = sum(w in GERMAN for w in words) + bool(re.search("[äöüß]", text.lower()))
    german += sum(len(w) > 7 and w.endswith(ENDINGS) for w in words)
    return "de" if german > sum(w in ENGLISH for w in words) else "en"
