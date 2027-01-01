"""Turn each written word into the letters the acoustic model knows. The written word is kept as is."""
import re
import unicodedata

from .numbers import expand_numbers

LETTERS = set("ءآأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىي")
VARIANTS = str.maketrans({"ٱ": "ا", "پ": "ب", "ڤ": "ف", "گ": "ك", "چ": "ج", "ک": "ك", "ی": "ي", "ہ": "ه"})
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬٪", "01234567890123456789.,%")
# A rough spelling of English words in Arabic letters: enough to find the word, not a transcription.
LATIN = [("tion", "شن"), ("sh", "ش"), ("ch", "تش"), ("th", "ث"), ("ph", "ف"), ("ck", "ك"), ("oo", "و"),
         ("ee", "ي"), ("ou", "او"), ("a", "ا"), ("b", "ب"), ("c", "ك"), ("d", "د"), ("e", "ي"), ("f", "ف"),
         ("g", "ج"), ("h", "ه"), ("i", "ي"), ("j", "ج"), ("k", "ك"), ("l", "ل"), ("m", "م"), ("n", "ن"),
         ("o", "و"), ("p", "ب"), ("q", "ك"), ("r", "ر"), ("s", "س"), ("t", "ت"), ("u", "و"), ("v", "ف"),
         ("w", "و"), ("x", "كس"), ("y", "ي"), ("z", "ز")]


def spoken_letters(word):
    """'٢٥%' -> letters of the spoken number; 'كِتَابٌ' -> 'كتاب'; '،' -> ''."""
    w = unicodedata.normalize("NFKC", word).translate(DIGITS).translate(VARIANTS)
    if re.search(r"\d", w):
        w = unicodedata.normalize("NFC", expand_numbers(w))
    if re.search(r"[A-Za-z]", w):
        w = unicodedata.normalize("NFD", w.lower()) if w.isascii() else w.lower()
        for a, b in LATIN:
            w = w.replace(a, b)
    return "".join(c for c in w if c in LETTERS)


def split_words(text):
    """[(written word, letters)]; a token with nothing to say joins the word before it."""
    out, lead = [], ""
    for tok in text.split():
        s = spoken_letters(tok)
        if s:
            out.append((f"{lead} {tok}".strip(), s))
            lead = ""
        elif out:
            out[-1] = (f"{out[-1][0]} {tok}", out[-1][1])
        else:
            lead = f"{lead} {tok}".strip()
    if not out:
        raise ValueError("the transcript has no words to align")
    return out
