"""Alignment with our own small neural model: it hears sounds in 10 ms steps and needs no diacritics."""
import re
import unicodedata

import librosa
import numpy as np
import torch

from .align import Word
from .net import HOP, NP, PID, SR, Mel, Net, graph, tokenize, viterbi, word_edges
from .pauses import fix
from .text import split_words

REPO = "you25ssef/Daad-Aligner"  # Hugging Face name of the published neural model
WINDOW, CONTEXT = 3000, 200  # frames: 30 s at a time, with 2 s of context on both sides
MAX_MINUTES = 10             # the alignment table grows with audio length x text length
PRIOR = 0.2                  # same value as in training
# Speech that is not in the transcript may be skipped between words, at this cost per 10 ms and per skip.
# Chosen on held-out clips, with and without words deleted from their transcripts.
SKIP_FRAME, SKIP_ENTRY = 1.5, 40.0
# The same for hesitations, but cheaper, because they are common and easy to recognise.
# Chosen on held-out clips, with and without real hesitations put between their words.
FILLER_FRAME, FILLER_ENTRY, FILLER_SOUNDS = 0.2, 30.0, "a aa i ii u uu Q h m n".split()
SPLIT_PAUSE = 10.0  # cost of a silence inside a word, after its first w or f ("fa... aah... mish")
SKIP_GAIN = 0.05  # skipping is used only if it raises the mean word score by this much
DOUBT = 0.1       # seconds: a word that moves more than this between the two tries is marked to check


def loosen(g, latin, skips=False, words=()):
    """Between words, allow a filler ("eeh", "aah", "mmm") that the transcript leaves out; with skips, any speech.
    Skips are not allowed beside English words: those fit so badly that skipping them would look better.
    words (as spelled for the network): those starting with w or f may also hold a filler and a silence after it."""
    allow, opt, pen, own = g
    filler, extra = torch.full((NP,), -1e4), torch.full((NP,), -SKIP_FRAME)
    filler[[PID[p] for p in FILLER_SOUNDS]] = -FILLER_FRAME
    extra[0] = -1e4
    rows, gap, seen = [], 0, {}  # silence number gap sits between word gap-1 and word gap
    for j, o in enumerate(own):
        rows.append((allow[j], opt[j], pen[j], o))
        seen[o] = seen.get(o, 0) + 1
        if 0 <= o < len(words) and seen[o] == 4 and len(words[o]) >= 3 and words[o][0] in "وف":  # 3 states for the letter, 1 for its vowel
            yes = torch.tensor(True)
            rows += [(filler, yes, torch.tensor(FILLER_ENTRY), o), (allow[0], yes, torch.tensor(SPLIT_PAUSE), o)]
        if o == -1:
            more = [(filler, FILLER_ENTRY)]
            if skips and not any(latin[max(0, gap - 1):gap + 1]):
                more.append((extra, SKIP_ENTRY))
            for s, entry in more:
                rows += [(s, opt[j], torch.tensor(entry), -1), (allow[j], opt[j], pen[j], -1)]
            gap += 1
    a, b, c, d = zip(*rows)
    return torch.stack(a), torch.stack(b), torch.stack(c), np.array(d)


def spell(word, rough, english=True):
    """Letters for the network: Arabic as written, English in lower case; words with digits get the rough spelling."""
    t = "".join(tokenize(word))
    if t and "*" not in t:
        return t
    if not english or re.search(r"\d", word):
        return rough
    parts = re.findall(r"[A-Za-z]+|[^A-Za-z]+", unicodedata.normalize("NFC", word))
    return "".join(p.lower() if p.isascii() and p.isalpha() else "".join(tokenize(p)) for p in parts) or rough


def is_neural(model):
    return model == REPO or str(model).endswith((".pt", ".safetensors"))


def read_weights(model):
    """A .pt or .safetensors file, or REPO to download it from Hugging Face. Returns (network, prior)."""
    if model == REPO:
        from huggingface_hub import hf_hub_download
        model = hf_hub_download(REPO, "model.safetensors")
    if str(model).endswith(".pt"):
        c = torch.load(model, map_location="cpu", weights_only=True)
        return c["net"], c["prior"]
    from safetensors.torch import load_file
    c = load_file(model)
    return {k[4:]: v for k, v in c.items() if k.startswith("net.")}, c["prior"]


class NeuralAligner:
    def __init__(self, model, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        net, prior = read_weights(model)
        size = net["inp.weight"].shape[0], 1 + max(int(k.split(".")[1]) for k in net if k.startswith("blocks."))
        self.net, self.mel = Net(size[0], deep=size[1]).to(self.device), Mel().to(self.device)
        self.net.load_state_dict(net)
        self.net.eval()
        self.prior = prior.to(self.device)
        self.snap_pauses = True  # False gives the network's own edges beside pauses
        self.english = True      # False spells English words with rough Arabic letters
        self.skip_extra = True   # False: every sound must belong to a word of the transcript

    @torch.inference_mode()
    def _log_probs(self, wav):
        m = self.mel(torch.from_numpy(wav).to(self.device))
        out = []
        for a in range(0, len(m), WINDOW):
            lo = max(0, a - CONTEXT)
            p = self.net(m[None, lo:a + WINDOW + CONTEXT])[0].float().log_softmax(-1)
            out.append(p[a - lo:a - lo + WINDOW])
        if not out:
            raise ValueError("the audio is too short to align")
        return torch.cat(out)

    def align(self, audio, text):
        """audio: a file path, or a mono 16 kHz float array. Returns a list of Word."""
        if isinstance(audio, np.ndarray):
            wav = audio.astype(np.float32)
        else:
            wav, _ = librosa.load(audio, sr=SR, mono=True)
        length = len(wav) / SR
        if length > MAX_MINUTES * 60:
            raise ValueError(f"audio over {MAX_MINUTES} minutes: split it, with its transcript, first")
        spelled = split_words(text)
        words = [w for w, _ in spelled]
        letters = ["".join(tokenize(w)) for w in words]
        # digits and English get their rough Arabic spelling; "any speech fits" went far off on real clips
        latin = ["*" in t for t in letters]
        letters = [spell(w, s, self.english) for w, s in spelled]
        lp, g = self._log_probs(wav), graph(letters)
        plain = self._place(wav, lp, g, words)
        if plain is None:
            raise ValueError(f"the transcript is too long for {length:.1f} s of audio: do they match?")
        if not self.skip_extra:
            return plain
        first = self._place(wav, lp, loosen(g, latin, False, letters), words) or plain
        second = self._place(wav, lp, loosen(g, latin, True, letters), words) or first
        gain = np.mean([w.score for w in second]) - np.mean([w.score for w in first])
        best = second if gain >= SKIP_GAIN else first
        for w, *tries in zip(best, plain, first, second):
            w.check = bool(max(np.ptp([a.start for a in tries]), np.ptp([a.end for a in tries])) > DOUBT)
        return best

    def _place(self, wav, lp, g, words):
        scores = (lp - PRIOR * self.prior)[None]
        # same result either way; the processor is about 3 times faster unless the transcript is long
        path = viterbi(scores.cpu() if len(g[1]) < 4000 else scores, [len(lp)], [g], max_skip=18)[0]
        if path is None:
            return None
        fit = (lp.cpu() + g[0][torch.as_tensor(path[0])]).amax(-1).exp().numpy()
        edges = word_edges(path[0], g[3], len(words))
        if self.snap_pauses:
            edges = fix(wav, edges)
        return [Word(w, round(float(a), 3), round(float(b), 3),
                     round(float(fit[round(a * SR / HOP):round(b * SR / HOP)].mean()), 3))
                for w, (a, b) in zip(words, edges)]
