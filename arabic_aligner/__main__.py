"""python -m arabic_aligner clip.wav transcript.txt -o clip.srt"""
import argparse
import sys
from pathlib import Path

from . import REPO, load_aligner, to_json, to_srt, to_textgrid

ap = argparse.ArgumentParser(prog="arabic_aligner", description="Find when each word of a transcript is spoken.")
ap.add_argument("audio")
ap.add_argument("transcript", help="a UTF-8 text file, or the text itself in quotes")
ap.add_argument("-o", "--out", help="output file: .json, .srt or .TextGrid (default: print a table)")
ap.add_argument("--model", default=REPO, help="a local model.safetensors (default: download it)")
ap.add_argument("--device", help="cuda or cpu")
a = ap.parse_args()

is_file = a.transcript.lower().endswith(".txt")
text = Path(a.transcript).read_text(encoding="utf-8-sig") if is_file else a.transcript
write = {".json": to_json, ".srt": to_srt, ".textgrid": to_textgrid}
if a.out and Path(a.out).suffix.lower() not in write:
    ap.error("the output file must end in .json, .srt or .TextGrid")
try:
    words = load_aligner(a.model, a.device).align(a.audio, text)
except ValueError as e:
    sys.exit(f"error: {e}")
unsure = sum(w.check for w in words)
if unsure:
    print(f"{unsure} of {len(words)} words may be in the wrong place: listen to them", file=sys.stderr)
if a.out:
    Path(a.out).write_text(write[Path(a.out).suffix.lower()](words), encoding="utf-8")
    print(f"{len(words)} words written to {a.out}")
else:
    sys.stdout.reconfigure(encoding="utf-8")
    for w in words:
        print(f"{w.start:8.3f} {w.end:8.3f}  {w.score:.2f}  {w.word}" + ("   <- check" if w.check else ""))
