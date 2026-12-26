"""Pure signal -> symbols helpers (no I/O), so they can be tested without models."""
import difflib
import re

import numpy as np

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def tuning_offset(midi):
    """How far (in semitones, -0.5..0.5) the singing sits from concert pitch on average,
    for recordings that are not tuned to A440."""
    x = np.asarray(midi, float)
    x = x[~np.isnan(x)]
    if not len(x):
        return 0.0
    offsets = np.arange(-0.5, 0.5, 0.05)
    spread = [np.mean(np.abs((x - o + 0.5) % 1 - 0.5)) for o in offsets]
    return round(float(offsets[int(np.argmin(spread))]), 2) + 0.0  # + 0.0: no "-0.0"


def f0_to_notes(midi, hop_s, min_dur=0.1, onsets=(), switch_s=0.06):
    """Segment a per-frame pitch track (float MIDI, NaN = unvoiced) into notes.

    Each voiced stretch is decoded with Viterbi over semitone states: leaving a note costs
    `switch_s` seconds' worth of one-semitone error, so vibrato and pitch hovering between two
    semitones stay one note and a slide becomes one step instead of a staircase.
    onsets: times (s) where the singer re-articulates; a held pitch is split there.
    """
    midi = np.asarray(midi, float).copy()
    idx = np.flatnonzero(~np.isnan(midi))
    for a, b in zip(idx[:-1], idx[1:]):  # bridge 1-2 frame dropouts inside a held note
        if 1 < b - a <= 3 and abs(midi[a] - midi[b]) < 1:
            midi[a + 1:b] = np.linspace(midi[a], midi[b], b - a + 1)[1:-1]
    voiced = ~np.isnan(midi)
    switch = switch_s / hop_s
    segs = []  # [start frame, end frame, pitch]
    edges = np.flatnonzero(np.diff(np.r_[0, voiced.astype(int), 0]))
    for s, e in zip(edges[::2], edges[1::2]):
        x = midi[s:e]
        states = np.arange(int(np.floor(x.min())), int(np.ceil(x.max())) + 1)
        cost = np.minimum((x[:, None] - states[None, :]) ** 2, 4.0)
        back = np.zeros(cost.shape, dtype=int)
        total = cost[0].copy()
        for i in range(1, len(x)):
            best = int(total.argmin())
            stay = total <= total[best] + switch
            back[i] = np.where(stay, np.arange(len(states)), best)
            total = np.where(stay, total, total[best] + switch) + cost[i]
        path = np.zeros(len(x), dtype=int)
        path[-1] = int(total.argmin())
        for i in range(len(x) - 1, 0, -1):
            path[i - 1] = back[i, path[i]]
        cuts = [0, *(np.flatnonzero(np.diff(path)) + 1), len(x)]
        segs += [[s + a, s + b, int(states[path[a]])] for a, b in zip(cuts[:-1], cuts[1:])]

    # a too-short note is an ornament or the slide into its neighbour: fold it in, or drop it if it stands alone
    short = lambda seg: (seg[1] - seg[0]) * hop_s < min_dur  # noqa: E731
    kept = []
    for k, seg in enumerate(segs):
        nxt = segs[k + 1] if k + 1 < len(segs) else None
        if not short(seg):
            kept.append(seg)
        elif nxt and nxt[0] == seg[1]:
            nxt[0] = seg[0]
        elif kept and kept[-1][1] == seg[0]:
            kept[-1][1] = seg[1]
    notes = []
    for s, e, pitch in kept:
        if notes and notes[-1][2] == pitch and notes[-1][1] == s:
            notes[-1][1] = e
        else:
            notes.append([s, e, pitch])
    out = []
    for s, e, pitch in notes:
        t0, t1 = float(s * hop_s), float(e * hop_s)
        cuts = [t0]
        for o in onsets:
            if o - cuts[-1] >= min_dur and t1 - o >= min_dur:
                cuts.append(float(o))
        for a, b in zip(cuts, [*cuts[1:], t1]):
            out.append({"t": round(a, 3), "d": round(b - a, 3), "midi": pitch})
    return out


_CJK = "\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af"


def tokenize(text):
    """Words to sing: whitespace-separated, except that each CJK character stands alone."""
    return [t for t in re.findall(f"[{_CJK}]|[^\\s{_CJK}]+", text) if _norm(t)]


def _norm(word):
    return re.sub(r"[\W_]+", "", word.lower())


def lyrics_from_lrc(synced, duration):
    """Word timings from line-synced lyrics ("[01:02.50] a line"), for when there is no
    transcription to align against: each line's words are spread evenly until the next line."""
    lines = []
    for raw in synced.splitlines():
        m = re.match(r"\s*\[(\d+):(\d+(?:\.\d+)?)\]\s*(.*)", raw)
        if m and tokenize(m[3]):
            lines.append((int(m[1]) * 60 + float(m[2]), tokenize(m[3])))
    words = []
    for k, (t, toks) in enumerate(lines):
        end = lines[k + 1][0] if k + 1 < len(lines) else duration
        step = min(0.5, max(0.05, (end - t) / len(toks)))
        words += [{"t": round(t + i * step, 3), "d": round(step, 3), "w": tok, **({"nl": True} if i == 0 else {})} for i, tok in enumerate(toks)]
    return words


_JUNK_LINE = re.compile(
    r"^\s*(?:[\[(].*[\])]|you might also like|see .+ live|get tickets as low as.+|\d+\s*contributors?.*|\d*embed)\s*$",
    re.IGNORECASE,
)


def lyric_lines(text):
    """The words to sing in each line of a lyrics text; section labels and pasted site boilerplate are dropped."""
    lines = []
    for raw in text.splitlines():
        line = re.sub(r"\d*Embed\s*$", "", raw)
        if _JUNK_LINE.fullmatch(line):
            continue
        toks = tokenize(line)
        if toks:
            lines.append(toks)
    return lines


def align_lyrics(heard_words, text, detail=False):
    """Put timings on the true lyrics, using a (mis)heard word-timed transcription.

    heard_words: [{t, d, w}] from speech recognition. text: the real lyrics, one line per line.
    Returns ([{t, d, w, nl?}], match) where nl marks the first word of a line and match (0..1)
    says how well the two agree - low means these are probably not the lyrics of this recording.
    With detail=True a third value says, per word, whether it was heard exactly as written.
    """
    heard = []
    for w in heard_words:
        toks = tokenize(w["w"])
        heard += [(_norm(tok), w["t"] + k * w["d"] / len(toks), w["d"] / len(toks)) for k, tok in enumerate(toks)]
    ref = []
    for line in text.splitlines():
        if re.fullmatch(r"\s*[\[(].*[\])]\s*", line):  # [Chorus], (x2)
            continue
        ref += [(tok, k == 0) for k, tok in enumerate(tokenize(line))]
    if not heard or not ref:
        return ([], 0.0, []) if detail else ([], 0.0)
    sm = difflib.SequenceMatcher(None, [h[0] for h in heard], [_norm(r[0]) for r in ref], autojunk=False)
    times = [None] * len(ref)
    exact = [False] * len(ref)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for i, j in zip(range(i1, i2), range(j1, j2)):
                times[j] = heard[i][1:]
                exact[j] = True
        elif tag == "replace":  # misheard stretch: spread the real words over the same time span
            start, end = heard[i1][1], heard[i2 - 1][1] + heard[i2 - 1][2]
            step = (end - start) / (j2 - j1)
            for k, j in enumerate(range(j1, j2)):
                times[j] = (start + k * step, step)
    j = 0
    while j < len(ref):  # words that were not heard at all: squeeze them in next to a timed neighbour
        if times[j] is not None:
            j += 1
            continue
        k = j
        while k < len(ref) and times[k] is None:
            k += 1
        n = k - j
        prev_end = sum(times[j - 1]) if j else None
        next_start = times[k][0] if k < len(ref) else None
        if next_start is None:
            start, width = prev_end or 0.0, n * 0.35
        else:
            width = n * 0.35 if prev_end is None else min(n * 0.35, max(0.0, next_start - prev_end))
            start = max(0.0, next_start - width)
        for m in range(n):
            times[j + m] = (start + m * width / n, max(width / n, 0.05))
        j = k
    words = []
    for (tok, first), (t, d) in zip(ref, times):
        words.append({"t": round(float(t), 3), "d": round(float(d), 3), "w": tok, **({"nl": True} if first else {})})
    match = round(sm.ratio(), 3)
    return (words, match, exact) if detail else (words, match)


def beat_grid(beats, total, default_step):
    """Segment boundaries (frames) covering 0..total: the beats, with an even grid
    wherever the tracker found none (drumless intros, breakdowns, whole songs)."""
    beats = [int(b) for b in beats if 0 < b < total]
    step = float(np.median(np.diff(beats))) if len(beats) >= 8 else default_step
    grid = [0]
    for b in [*beats, total]:
        gap = b - grid[-1]
        if gap > 1.5 * step:
            grid += [int(round(x)) for x in np.linspace(grid[-1], b, int(round(gap / step)) + 1)[1:-1]]
        grid.append(b)
    return np.array(grid)


# quality -> (intervals, handicap). Triads win ties: a richer chord has to earn its label.
QUALITIES = {
    "": ((0, 4, 7), 0.0), "m": ((0, 3, 7), 0.0),
    "7": ((0, 4, 7, 10), 0.04), "maj7": ((0, 4, 7, 11), 0.04), "m7": ((0, 3, 7, 10), 0.04),
    "sus4": ((0, 5, 7), 0.06), "sus2": ((0, 2, 7), 0.06), "dim": ((0, 3, 6), 0.06),
}
BASS_WEIGHT = 0.15  # how much the bass note votes for the root (tells Am7 from C, Csus2 from Gsus4)
SWITCH_COST = 0.12  # score a new chord must gain over staying put, per change


def chords_from_chroma(chroma, bounds, bass=None):
    """Label each chroma column (12 x N, one per beat) with a chord.

    bounds: N+1 segment boundary times in seconds.
    bass: optional 12 x N chroma of the bass stem. All-zero chroma columns are silence (no chord).
    """
    # shortcut: template matching + Viterbi smoothing (no slash chords, 9ths, aug),
    # upgrade to a trained chord model if the labels are not good enough to play along to.
    quals = list(QUALITIES)
    templates = np.zeros((len(quals) * 12, 12))
    for q, name in enumerate(quals):
        for root in range(12):
            templates[q * 12 + root, [(root + i) % 12 for i in QUALITIES[name][0]]] = 1
    templates /= np.linalg.norm(templates, axis=1, keepdims=True)
    norm = np.linalg.norm(chroma, axis=0)
    silent = norm < 1e-6
    scores = templates @ (chroma / (norm + 1e-9))
    scores -= np.repeat([QUALITIES[q][1] for q in quals], 12)[:, None]
    if bass is not None:
        scores += BASS_WEIGHT * np.tile(bass / (bass.max(axis=0, keepdims=True) + 1e-9), (len(quals), 1))
    scores[:, silent] = 0

    # Viterbi: the best label sequence when every chord change costs SWITCH_COST
    n = scores.shape[1]
    back = np.zeros((n, len(templates)), dtype=int)
    total = scores[:, 0].copy()
    for i in range(1, n):
        best = int(total.argmax())
        stay = total >= total[best] - SWITCH_COST
        back[i] = np.where(stay, np.arange(len(templates)), best)
        total = np.where(stay, total, total[best] - SWITCH_COST) + scores[:, i]
    idx = np.zeros(n, dtype=int)
    idx[-1] = int(total.argmax())
    for i in range(n - 1, 0, -1):
        idx[i - 1] = back[i, idx[i]]

    chords = []
    for i, k in enumerate(idx):
        if silent[i]:
            continue
        label, t = NAMES[k % 12] + quals[k // 12], round(float(bounds[i]), 3)
        if chords and chords[-1]["label"] == label and abs(chords[-1]["t"] + chords[-1]["d"] - t) < 0.01:
            chords[-1]["d"] = round(float(bounds[i + 1]) - chords[-1]["t"], 3)
        else:
            chords.append({"t": t, "d": round(float(bounds[i + 1] - bounds[i]), 3), "label": label})
    return chords


_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def estimate_key(chroma):
    """Song key from chroma (12 x N), by Krumhansl-Schmuckler profile correlation."""
    mean = chroma.mean(axis=1)
    best = max(
        (float(np.corrcoef(np.roll(profile, tonic), mean)[0, 1]), tonic, mode)
        for mode, profile in (("major", _KS_MAJOR), ("minor", _KS_MINOR)) for tonic in range(12)
    )
    return {"tonic": best[1], "mode": best[2]}
