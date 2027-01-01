"""English words inside Arabic speech: spelling -> a chain of sound sets, for the neural model.

English spelling doesn't fix the vowel, and Arabic speakers change some consonants (p/b, v/f, th/s/t), so each
state allows every likely sound. Letters that are often silent may be skipped.
"""
import re

VOWEL = "a aa i ii u uu"
# (pattern, [(allowed sounds, may be skipped)]); the first match wins, longest patterns first
RULES = [(re.compile(p), s) for p, s in [
    (r"tions?$", [("SH", False), (VOWEL, True), ("n", False)]),
    (r"tion|sion|cian", [("SH J", False), (VOWEL, True), ("n", False)]),
    (r"tial|cial", [("SH", False), (VOWEL, True), ("l LL", False)]),
    (r"tious|cious", [("SH", False), (VOWEL, True), ("s", False)]),
    (r"ture", [("SH t", False), (VOWEL, True), ("r", True)]),
    (r"sch", [("s SH", False), ("k", True)]),
    (r"tch|ch", [("t", True), ("SH k", False)]),
    (r"sh", [("SH", False)]),
    (r"th", [("TH DH t d s z", False)]),
    (r"ph", [("f", False)]),
    (r"gh(?=t)", []),
    (r"gh", [("f g", True)]),
    (r"^kn|^gn", [("n", False)]),
    (r"^wr", [("r", False)]),
    (r"^wh", [("w h", False)]),
    (r"^x", [("z k", False)]),
    (r"mb$", [("m", False), ("b", True)]),
    (r"ng$", [("n", False), ("g k", True)]),
    (r"ing", [(VOWEL, True), ("n", False), ("g k", True)]),
    (r"ck|cc(?![eiy])|q", [("k q", False)]),
    (r"cc(?=[eiy])", [("k", False), ("s", False)]),
    (r"sc(?=[eiy])", [("s", False)]),
    (r"c(?=[eiy])", [("s", False)]),
    (r"c", [("k", False)]),
    (r"dge?", [("d", True), ("J g", False)]),
    (r"d(?=d)|b(?=b)|f(?=f)|g(?=g)|l(?=l)|m(?=m)|n(?=n)|p(?=p)|r(?=r)|s(?=s)|t(?=t)|z(?=z)", []),
    (r"g(?=[eiy])", [("J g", False)]),
    (r"g", [("g GH", False)]),
    (r"j", [("d", True), ("J g", False)]),
    (r"x", [("k g", False), ("s z", False)]),
    (r"(?<=[aeiouy])s(?=[aeiouy])", [("s z J SH", False)]),
    (r"s$", [("s z", False)]),
    (r"ss?u(?=r)", [("SH s J", False), (VOWEL, True)]),
    (r"s", [("s z", False)]),
    (r"ti(?=[ao])", [("SH t", False), (VOWEL, True)]),
    (r"l(?=[kf]$)|l(?=d$)", [("l LL", True)]),
    (r"(?<=[^aeiouyl])les?$", [(VOWEL, True), ("l LL", False), ("s z", True)]),
    (r"(?<=[^aeiouy])es$", [(VOWEL, True), ("s z", False)]),
    (r"(?<=[^aeiouy])ed$", [(VOWEL, True), ("d t", False)]),
    (r"(?<=[^aeiouy])e$", [(VOWEL, True)]),
    (r"(?<=[aeiouy])w", [("w u uu", True)]),
    (r"u(?=[aeio])", [("w u uu", True)]),
    (r"y(?=[aeiou])", [("j i ii", False)]),
    (r"[aeiouy]+", [(VOWEL, False), ("j w " + VOWEL, True)]),
    (r"r", [("r", True)]),
    (r"h", [("h HH", True)]),
    (r"b", [("b", False)]), (r"d", [("d DD", False)]), (r"f", [("f", False)]), (r"k", [("k", False)]),
    (r"l", [("l LL", False)]), (r"m", [("m", False)]), (r"n", [("n", False)]), (r"p", [("p b", False)]),
    (r"t", [("t TT d", False)]), (r"v", [("v f", False)]), (r"w", [("w", False)]), (r"z", [("z s", False)]),
]]
NAMES = dict(a="a ii", b="b|a i ii", c="s|a i ii", d="d|a i ii", e="i ii", f="a i|f", g="J g|a i ii", h="a i ii|SH", i="a aa|j i ii",
             j="J g|a i ii", k="k|a i ii", l="a i|l LL", m="a i|m", n="a i|n", o="a u uu", p="p b|a i ii", q="k|j|u uu", r="a aa|r",
             s="a i|s", t="t|a i ii", u="j|u uu", v="v f|a i ii", w="d|a|b|l|j|u uu", x="a i|k|s", y="w|a aa|j i", z="z|a i ii")


def english_states(word):
    """[(allowed sounds, may be skipped, penalty)] for one lower-case word of Latin letters."""
    if len(word) > 1 and not re.search("[aeiouy]", word) or len(word) == 1 and word not in "ai":
        return [(s, False, 0.0) for c in word for s in NAMES[c].split("|")]  # said letter by letter
    out, i = [], 0
    while i < len(word):
        for pat, states in RULES:
            m = pat.match(word, i)
            if m and m.end() > i:
                out += [(s, o, 0.0) for s, o in states]
                i = m.end()
                break
        else:
            i += 1
    return out or [(VOWEL, False, 0.0)]
