"""The Word result and its output formats."""
import json
from dataclasses import asdict, dataclass


@dataclass
class Word:
    word: str
    start: float
    end: float
    score: float  # 0 to 1, how well the sound fits the letters; low means check this word
    check: bool = False  # True: the neural model found two different places for this word, listen to it


def to_json(words):
    return json.dumps([asdict(w) for w in words], ensure_ascii=False, indent=1)


def to_srt(words, max_words=7, max_gap=0.6):
    """Subtitles: a new line after max_words, a long pause, or the end of a sentence."""
    def clock(t):
        ms = round(t * 1000)
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"

    lines, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        if not nxt or len(cur) == max_words or nxt.start - w.end > max_gap or w.word[-1] in ".!?؟":
            lines.append(cur)
            cur = []
    return "".join(f"{n}\n{clock(c[0].start)} --> {clock(c[-1].end)}\n{' '.join(w.word for w in c)}\n\n"
                   for n, c in enumerate(lines, 1))


def to_textgrid(words):
    """A Praat TextGrid with one tier of words; pauses are empty intervals."""
    iv, t = [], 0.0
    for w in words:
        if w.start > t:
            iv.append((t, w.start, ""))
        iv.append((w.start, w.end, w.word.replace('"', '""')))
        t = w.end
    head = (f'File type = "ooTextFile"\nObject class = "TextGrid"\n\nxmin = 0\nxmax = {t}\ntiers? <exists>\n'
            f'size = 1\nitem []:\n    item [1]:\n        class = "IntervalTier"\n        name = "words"\n'
            f'        xmin = 0\n        xmax = {t}\n        intervals: size = {len(iv)}\n')
    return head + "".join(f'        intervals [{n}]:\n            xmin = {a}\n            xmax = {b}\n'
                          f'            text = "{x}"\n' for n, (a, b, x) in enumerate(iv, 1))
