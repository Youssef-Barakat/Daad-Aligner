"""Word edges next to a pause, moved to where the sound itself starts or stops.

The network was taught with timings that pad words into the silence around them. The settings were
chosen on hand-checked clips in other languages, not on any Arabic test."""
import numpy as np

START = dict(level=0.5, reach=0.12, shift=-0.02)
END = dict(level=0.1, reach=0.12, shift=-0.01)
STEP = 80  # 5 ms at 16 kHz


def loudness(wav):
    """dB in 10 ms windows; value i is centred on i * 5 ms."""
    p = np.concatenate([[0.0], np.cumsum(np.pad(np.append(wav[0], wav[1:] - 0.97 * wav[:-1]).astype(np.float64), STEP) ** 2)])
    return 10 * np.log10((p[2 * STEP::STEP] - p[:-2 * STEP:STEP]) / (2 * STEP) + 1e-10)


def snap(db, t, lo, hi, is_end, level, reach, shift, loud):
    """t: rough edge (s). lo, hi: limits the edge may not cross. Threshold: `level` of the way from the pause's floor to loud speech."""
    a, b = (max(lo, t - reach), min(hi, t + 0.02)) if is_end else (max(lo, t - 0.02), min(hi, t + reach))
    i, j = int(round(a / 0.005)), min(int(round(b / 0.005)) + 1, len(db))
    if j - i < 3:
        return t
    w = db[i:j]
    floor = np.sort(w)[:3].mean()
    if loud - floor < 15:  # no clear silence here
        return t
    on = np.flatnonzero(w > floor + level * (loud - floor))
    if not len(on):
        return t
    return float(np.clip((i + (on[-1] if is_end else on[0])) * 0.005 + shift, a, b))


def fix(wav, edges, start=START, end=END, gap=0.02):
    """edges: (start, end) of each word. Only edges beside a pause of `gap` seconds or more are moved."""
    db = loudness(np.asarray(wav))
    loud, n, out = np.quantile(db, 0.95), len(edges), [list(e) for e in edges]
    for k, (s, e) in enumerate(edges):
        mid = (s + e) / 2
        if k == 0 or s - edges[k - 1][1] >= gap:
            out[k][0] = snap(db, s, 0.0, mid, False, loud=loud, **start)
        if k == n - 1 or edges[k + 1][0] - e >= gap:
            out[k][1] = snap(db, e, mid, len(wav) / 16000, True, loud=loud, **end)
    for a, b in zip(out, out[1:]):  # both sides of a very short pause may have moved towards each other
        if a[1] > b[0]:
            a[1] = b[0] = (a[1] + b[0]) / 2
    return [tuple(x) for x in out]
