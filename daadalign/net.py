"""Shared parts of the neural aligner: text to state graph, features, network, Viterbi.

Plain (unvowelled) Arabic letters are turned into a chain of states. A state allows a SET of sounds
(jeem: dʒ or g; qaf: q, ʔ or g), and some states may be skipped (short vowels, hamza, tanween), so
neither a diacritiser nor a dialect setting is needed. Latin words and digits become a wildcard
that accepts any speech sound.
"""
import re
import unicodedata

import numpy as np
import torch
import torch.nn as nn

from .english import english_states

SR, HOP, WIN, NFFT, NMEL = 16000, 160, 400, 512, 80
PHONES = ("SIL Q b t TH J HH x d DH r z s SH AY GH f q k l m n h w j "
          "SS DD TT ZZ LL v p g a i u aa ii uu").split()
PID = {p: i for i, p in enumerate(PHONES)}
NP = len(PHONES)

# ---------------------------------------------------------------- text
MARKS = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")
TOKEN = re.compile("[\u0621-\u063a\u0641-\u064a\u0671\u067e\u0686\u06a4\u06af]+|[A-Za-z0-9\u0660-\u0669\u06f0-\u06f9][A-Za-z0-9\u0660-\u0669\u06f0-\u06f9'.,%:]*")
ARABIC = re.compile("[\u0621-\u06af]")
LETTER = {
    "ب": "b", "ت": "t", "ث": "TH t s", "ج": "J g", "ح": "HH", "خ": "x", "د": "d", "ذ": "DH d z",
    "ر": "r", "ز": "z", "س": "s", "ش": "SH", "ص": "SS s", "ض": "DD ZZ d", "ط": "TT t", "ظ": "ZZ DD z",
    "ع": "AY", "غ": "GH", "ف": "f", "ق": "q Q g", "ك": "k", "ل": "l LL", "م": "m", "ن": "n",
    "ه": "h", "ڤ": "v f", "پ": "p b", "گ": "g", "چ": "J SH",
}
V = "a i u"


def tokenize(text):
    """Undiacritised words; anything with Latin letters or digits becomes '*'."""
    text = MARKS.sub("", unicodedata.normalize("NFC", text))
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", text)
    return [t if ARABIC.match(t) and not re.search("[\u0660-\u0669]", t) else "*" for t in TOKEN.findall(text)]


def word_states(w):
    """[(allowed sounds, optional, penalty)] for one word."""
    if w == "*":
        return [(" ".join(PHONES[1:]), False, 0.0)] * 4  # at least 40 ms of any speech
    parts = re.findall("[a-z]+|[^a-z]+", w)  # an English word may carry an Arabic prefix or ending
    if len(parts) > 1 or parts and parts[0].isascii() and w != "*":
        return [s for p in parts for s in (english_states(p) if p.isascii() else word_states(p))]
    st, n, art = [], len(w), w.find("ال") if re.match("[وفبك]{0,2}ال..", w) else -1
    for i, c in enumerate(w):
        if c in "ءأإؤئ":
            st.append(({"ؤ": "Q w", "ئ": "Q j ii"}.get(c, "Q"), True, 0.0))
            st.append((V, True, 0.0))
        elif c in "اٱ":
            if i == 0 or i == art:
                st += [("Q", True, 0.0), (V, True, 0.0)]
            else:
                st.append(("aa a", n > 2 and i == n - 1, 0.0))
        elif c == "آ":
            st += [("Q", True, 0.0), ("aa a", False, 0.0)]
        elif c == "ى":
            st.append(("aa a ii i", False, 0.0))
        elif c == "و":
            st += [("w uu u", False, 0.0), (V, True, 0.0)]
        elif c == "ي":
            st += [("j ii i", False, 0.0), (V, True, 0.0)]
        elif c == "ة":
            st += [("t h", True, 0.0), (V, True, 0.0)]
        elif c in LETTER:
            st += [(LETTER[c], i == art + 1 and art >= 0 or c == "ه" and i == n - 1 and n > 1, 0.0),
                   (V, True, 0.0)]
    if n > 2 and w[-1] not in "ويى":
        st.append(("n", True, 2.0))  # tanween
    return st


def graph(words):
    """States of a clip: optional silence, word, optional silence, word, ..."""
    rows, owner = [("SIL", True, 0.0)], [-1]
    for k, w in enumerate(words):
        s = word_states(w)
        if s and all(o for _, o, _ in s):
            s[0] = (s[0][0], False, s[0][2])
        s = [x for x in s for _ in range(1 if x[1] or w == "*" else 3)]  # a sound that must be there lasts 30 ms or more
        rows += s + [("SIL", True, 0.0)]
        owner += [k] * len(s) + [-1]
    allow = torch.full((len(rows), NP), -1e4)
    for j, (ph, _, _) in enumerate(rows):
        allow[j, [PID[p] for p in ph.split()]] = 0.0
    return (allow, torch.tensor([o for _, o, _ in rows]), torch.tensor([p for _, _, p in rows]),
            np.array(owner))


# ---------------------------------------------------------------- features
def mel_bank():
    f = lambda h: 700 * (10 ** (h / 2595) - 1)
    pts = f(np.linspace(2595 * np.log10(1 + 20 / 700), 2595 * np.log10(1 + 7800 / 700), NMEL + 2))
    hz = np.linspace(0, SR / 2, NFFT // 2 + 1)
    up = (hz - pts[:-2, None]) / (pts[1:-1] - pts[:-2])[:, None]
    dn = (pts[2:, None] - hz) / (pts[2:] - pts[1:-1])[:, None]
    return torch.tensor(np.maximum(0, np.minimum(up, dn)), dtype=torch.float32)


class Mel(nn.Module):
    """Log-mel, one frame per 10 ms; frame t is centred on (t + 0.5) * 10 ms."""

    def __init__(self):
        super().__init__()
        self.register_buffer("fb", mel_bank())
        self.register_buffer("win", torch.hann_window(WIN))

    def forward(self, x):
        n = x.shape[-1] // HOP
        pad = (NFFT - HOP) // 2
        x = nn.functional.pad(x, (pad, pad + HOP))
        s = torch.stft(x, NFFT, HOP, WIN, self.win, center=False, return_complex=True).abs() ** 2
        return torch.log(self.fb @ s + 1e-7)[..., :n].transpose(-1, -2)


# ---------------------------------------------------------------- network
class Block(nn.Module):
    def __init__(self, d, k, dil, drop):
        super().__init__()
        self.dw = nn.Conv1d(d, d, k, padding=dil * (k // 2), dilation=dil, groups=d)
        self.norm = nn.GroupNorm(1, d)
        self.a, self.b, self.drop = nn.Conv1d(d, 3 * d, 1), nn.Conv1d(3 * d, d, 1), nn.Dropout(drop)

    def forward(self, x):
        return x + self.drop(self.b(nn.functional.gelu(self.a(self.norm(self.dw(x))))))


class Net(nn.Module):
    """Frame classifier with a short view (0.3 to 0.6 s each side), so edges stay sharp."""

    def __init__(self, d=384, drop=0.1, deep=10):
        super().__init__()
        self.inp = nn.Conv1d(NMEL, d, 3, padding=1)
        self.blocks = nn.Sequential(*[Block(d, 5, dil, drop) for dil in [(1, 1, 2, 1, 2, 1, 3, 1, 3, 1)[i % 10] for i in range(deep)]])
        self.out = nn.Sequential(nn.GroupNorm(1, d), nn.Conv1d(d, NP, 1))

    def forward(self, mel, mask=None):
        """mel (B, T, 80), mask (B, T) true on real frames -> logits (B, T, NP)."""
        if mask is None:
            mask = torch.ones(mel.shape[:2], dtype=torch.bool, device=mel.device)
        m = mask[..., None].float()
        mean = (mel * m).sum((1, 2), keepdim=True) / (m.sum((1, 2), keepdim=True) * NMEL)
        std = (((mel - mean) ** 2 * m).sum((1, 2), keepdim=True) / (m.sum((1, 2), keepdim=True) * NMEL)).sqrt()
        x = ((mel - mean) / (std + 1e-3) * m).transpose(1, 2)
        return self.out(self.blocks(self.inp(x))).transpose(1, 2)


# ---------------------------------------------------------------- Viterbi
@torch.no_grad()
def viterbi(scores, lens, graphs, max_skip=14):
    """scores (B, T, NP) log scores. Returns per clip (state per frame, mean score) or None if it can't fit.

    From state j a path may stay, or move to j+1, or further if every state jumped over is optional.
    """
    dev, B, T = scores.device, scores.shape[0], scores.shape[1]
    S = max(len(g[1]) for g in graphs)
    allow = torch.full((B, S, NP), -1e4, device=dev)
    opt = torch.zeros((B, S), dtype=torch.bool, device=dev)
    pen = torch.zeros((B, S), device=dev)
    ns = torch.tensor([len(g[1]) for g in graphs], device=dev)
    for b, (a, o, p, _) in enumerate(graphs):
        allow[b, :len(o)], opt[b, :len(o)], pen[b, :len(o)] = a.to(dev), o.to(dev), p.to(dev)
    # jump[k][b, j]: may state j be entered from j-k
    ok, jump = torch.ones((B, S), dtype=torch.bool, device=dev), []
    for k in range(1, max_skip + 1):
        m = torch.zeros((B, S), dtype=torch.bool, device=dev)
        m[:, k:] = ok[:, k:]
        jump.append(m)
        nxt = torch.zeros_like(ok)
        nxt[:, k:] = ok[:, k:] & opt[:, :S - k]  # to jump k+1, state j-k must be optional too
        ok = nxt
    J = torch.stack(jump)
    lead = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=dev), opt[:, :-1]], 1).cumprod(1).bool()
    idx = torch.arange(S, device=dev)
    tail = torch.stack([(torch.cat([opt[b], opt.new_ones(1)])[1:] | (idx >= ns[b] - 1)).flip(0).cumprod(0).flip(0).bool()
                        & (idx < ns[b]) for b in range(B)])
    NEG = -1e9
    em = lambda t: (scores[:, t, None, :] + allow).amax(-1)  # (B, S)
    v = torch.where(lead, em(0) - pen, torch.full((B, S), NEG, device=dev))
    back = torch.zeros((T, B, S), dtype=torch.uint8, device=dev)
    best = torch.full((B,), NEG, device=dev)
    last = torch.zeros(B, dtype=torch.long, device=dev)
    lens_t = torch.as_tensor(lens, device=dev)
    for t in range(T):
        if t:
            c = [v]
            for k in range(1, max_skip + 1):
                q = torch.full_like(v, NEG)
                q[:, k:] = v[:, :S - k]
                c.append(torch.where(J[k - 1], q - pen, NEG))
            v, arg = torch.stack(c).max(0)
            back[t] = arg.to(torch.uint8)
            v = v + em(t)
        end = lens_t == t + 1
        s, j = torch.where(tail, v, NEG).max(1)
        best, last = torch.where(end, s, best), torch.where(end, j, last)
    back, best, last = back.cpu().numpy(), best.cpu().numpy(), last.cpu().numpy()
    out = []
    for b, n in enumerate(lens):
        if best[b] < -5e3:
            out.append(None)
            continue
        path, j = np.empty(n, np.int32), last[b]
        for t in range(n - 1, -1, -1):
            path[t] = j
            j -= back[t, b, j]
        out.append((path, best[b] / n))
    return out


def word_edges(path, owner, n_words):
    """(start, end) seconds of each word from the state path."""
    o = owner[path]
    e = []
    for k in range(n_words):
        t = np.flatnonzero(o == k)
        e.append((t[0] * HOP / SR, (t[-1] + 1) * HOP / SR) if len(t) else None)
    return e


def frame_labels(path, g, scores):
    """Sound chosen on each frame: the best one its state allows; wildcard frames are -100 (no label)."""
    allow = g[0][torch.as_tensor(path)]
    lab = (scores.cpu() + allow).argmax(-1)
    lab[(allow == 0).sum(-1) > 10] = -100
    return lab
