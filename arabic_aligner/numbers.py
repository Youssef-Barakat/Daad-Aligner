"""Read digits as diacritised Arabic words.

Output is fully diacritised so it passes the diacritic check and goes
straight to the phonemiser. Numbers are read as standalone cardinals in the
nominative, masculine counting form, which is how newsreaders usually say a
bare number or a year. Agreement with a following counted noun (gender,
case) is not modelled.
"""

import re

ONES = {
    0: "صِفْر", 1: "وَاحِدٌ", 2: "اثْنَانِ", 3: "ثَلَاثَةٌ", 4: "أَرْبَعَةٌ",
    5: "خَمْسَةٌ", 6: "سِتَّةٌ", 7: "سَبْعَةٌ", 8: "ثَمَانِيَةٌ", 9: "تِسْعَةٌ",
    10: "عَشَرَةٌ",
}
# Unit word inside 13-19 (no tanween, fatha ending).
TEEN_UNITS = {
    3: "ثَلَاثَةَ", 4: "أَرْبَعَةَ", 5: "خَمْسَةَ", 6: "سِتَّةَ", 7: "سَبْعَةَ",
    8: "ثَمَانِيَةَ", 9: "تِسْعَةَ",
}
TENS = {
    2: "عِشْرُونَ", 3: "ثَلَاثُونَ", 4: "أَرْبَعُونَ", 5: "خَمْسُونَ",
    6: "سِتُّونَ", 7: "سَبْعُونَ", 8: "ثَمَانُونَ", 9: "تِسْعُونَ",
}
HUNDREDS = {
    1: "مِئَةٌ", 2: "مِئَتَانِ", 3: "ثَلَاثُمِئَةٍ", 4: "أَرْبَعُمِئَةٍ",
    5: "خَمْسُمِئَةٍ", 6: "سِتُّمِئَةٍ", 7: "سَبْعُمِئَةٍ", 8: "ثَمَانِيمِئَةٍ",
    9: "تِسْعُمِئَةٍ",
}
# (singular, dual, plural used after 3-10, accusative singular after 11-99,
#  genitive singular after 100+)
SCALES = [
    (10**9, ("مِلْيَارٌ", "مِلْيَارَانِ", "مِلْيَارَاتٍ", "مِلْيَارًا", "مِلْيَارٍ")),
    (10**6, ("مِلْيُونٌ", "مِلْيُونَانِ", "مَلَايِينَ", "مِلْيُونًا", "مِلْيُونٍ")),
    (10**3, ("أَلْفٌ", "أَلْفَانِ", "آلَافٍ", "أَلْفًا", "أَلْفٍ")),
]
WA = "وَ"


def _below_100(n: int) -> str:
    if n <= 10:
        return ONES[n]
    if n == 11:
        return "أَحَدَ عَشَرَ"
    if n == 12:
        return "اثْنَا عَشَرَ"
    if n < 20:
        return f"{TEEN_UNITS[n - 10]} عَشَرَ"
    tens, ones = divmod(n, 10)
    if ones == 0:
        return TENS[tens]
    return f"{ONES[ones]} {WA}{TENS[tens]}"


def _below_1000(n: int) -> str:
    h, rest = divmod(n, 100)
    parts = []
    if h:
        parts.append(HUNDREDS[h])
    if rest:
        parts.append(_below_100(rest))
    return f" {WA}".join(parts)


def _construct(phrase: str) -> str:
    """Put the last word of a count in construct state (idafa): no tanween, dual loses its nun."""
    if phrase.endswith("انِ"):
        return phrase[:-2]
    if phrase.endswith("\u064C"):
        return phrase[:-1] + "\u064F"
    if phrase.endswith("\u064D"):
        return phrase[:-1] + "\u0650"
    return phrase


def _scale_phrase(count: int, forms) -> str:
    sing, dual, plural, acc, gen = forms
    if count == 1:
        return sing
    if count == 2:
        return dual
    if 3 <= count <= 10:
        return f"{_construct(_below_1000(count))} {plural}"
    if count % 100 in range(11, 100):
        return f"{_below_1000(count)} {acc}"
    return f"{_construct(_below_1000(count))} {gen}"


def number_to_words(n: int) -> str:
    if n == 0:
        return ONES[0]
    if n < 0:
        return "سَالِبُ " + number_to_words(-n)
    parts = []
    for value, forms in SCALES:
        count, n = divmod(n, value)
        if count:
            parts.append(_scale_phrase(count, forms))
    if n:
        parts.append(_below_1000(n))
    return f" {WA}".join(parts)


def _decimal_to_words(int_part: str, frac_part: str) -> str:
    frac = frac_part.lstrip("0")
    words = number_to_words(int(int_part)) + " فَاصِلَةُ "
    zeros = len(frac_part) - len(frac)
    words += " ".join([ONES[0]] * zeros)
    if frac:
        words += (" " if zeros else "") + number_to_words(int(frac))
    return words


_NUM_RE = re.compile(r"(\d+)(?:\.(\d+))?(\s*%)?")


def expand_numbers(text: str) -> str:
    """Replace ASCII digits (after normalisation) with Arabic words."""
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)  # 1,000 -> 1000

    def repl(m):
        int_part, frac_part, pct = m.group(1), m.group(2), m.group(3)
        if len(int_part) > 12:
            return " ".join(ONES[int(d)] for d in int_part)  # read long codes digit by digit
        words = _decimal_to_words(int_part, frac_part) if frac_part else number_to_words(int(int_part))
        if pct:
            words += " بِالْمِئَةِ"
        return f" {words} "

    text = _NUM_RE.sub(repl, text)
    return re.sub(r"\s+", " ", text).strip()
