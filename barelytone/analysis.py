"""Pure signal -> symbols helpers (no I/O), so they can be tested without models."""
import difflib
import re

import numpy as np

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_SCALES = {"major": {0, 2, 4, 5, 7, 9, 11}, "minor": {0, 2, 3, 5, 7, 8, 10}}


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


def _best_pitch(m, w, states, key_pen):
    err = np.minimum(np.abs(m[:, None] - states[None, :]), 2.0) * w[:, None]
    return int(states[int((err.sum(axis=0) + key_pen * w.sum()).argmin())])


def f0_to_notes(
    midi, hop_s, *, confidence=None, loudness_db=None, key=None, onsets=(),
    pitch_hold_s=0.08, key_penalty=0.15, min_dur=0.08, voicing_thresh=0.25,
):
    """Segment a per-frame pitch track (float MIDI, NaN = unvoiced) into notes.

    Uses exact dynamic programming over integer semitones + gaps (adapted from SwiftF0's
    `segment_notes`):
    - offpitch = c * min(|m - mu|, 2) + out-of-key soft penalty
    - unvoiced = -ln(c / (1 - c)) shifted so `voicing_thresh` is neutral (handles quiet separated vocals)
    - quiet = dB below the local loudness plateau (64 ms on both sides, 3 dB margin)
    - beta = pitch_hold_s / hop_s penalty per new note

    When `onsets` (syllable start times) are provided, held pitches spanning multiple syllables
    are split at the subsequent syllable onsets (snapping to a nearby loudness dip within 50 ms)
    and tiny ±1-semitone ornaments inside a syllable are folded into their longer neighbour.
    """
    m = np.asarray(midi, float)
    n = len(m)
    valid = np.isfinite(m) & (m > 0)
    if not valid.any():
        return []
    m_clean = np.where(valid, m, 0.0)
    if confidence is None:
        w = np.where(valid, 0.95, 0.05)
        q = -np.log(w / (1.0 - w))
    else:
        raw_c = np.where(valid, np.clip(np.asarray(confidence, float), 0.0, 1.0), 0.0)
        cc = np.clip(raw_c, 0.01, 0.99)
        logit = np.log(cc / (1.0 - cc)) - np.log(voicing_thresh / (1.0 - voicing_thresh))
        w = np.where(valid, 1.0 / (1.0 + np.exp(-logit)), 0.0)
        q = -logit
    if loudness_db is not None:
        level = np.asarray(loudness_db, float)
        half = max(1, int(round(0.064 / hop_s)))
        pad = np.pad(level, half, mode="symmetric")
        left = np.maximum.reduce([pad[j:j + n] for j in range(half + 1)])
        right = np.maximum.reduce([pad[half + j:half + j + n] for j in range(half + 1)])
        q = q + np.maximum(0.0, np.minimum(left, right) - level - 10.0 * np.log10(2.0))
    else:
        level = None

    states = np.arange(int(np.floor(m[valid].min())), int(np.ceil(m[valid].max())) + 1)
    if key and key.get("mode") in _SCALES:
        scale = _SCALES[key["mode"]]
        tonic = int(key["tonic"])
        key_pen = np.array([0.0 if (int(s) - tonic) % 12 in scale else key_penalty for s in states])
    else:
        key_pen = np.zeros(len(states))

    beta = pitch_hold_s / hop_s
    vn = np.full(len(states), np.inf)
    note_start = np.zeros(len(states), dtype=np.intp)
    back = np.zeros(n + 1, dtype=np.intp)
    kind = np.full(n + 1, -1, dtype=np.intp)
    work = np.empty(len(states))
    best = 0.0
    for t in range(n):
        start = best + beta
        new = start < vn
        note_start[new] = t
        np.minimum(vn, start, out=vn)
        np.subtract(states, m_clean[t], out=work)
        np.abs(work, out=work)
        np.minimum(work, 2.0, out=work)
        work += key_pen
        work *= w[t]
        work += q[t]
        vn += work
        j = int(np.argmin(vn))
        if vn[j] < best:
            best = float(vn[j])
            back[t + 1] = note_start[j]
            kind[t + 1] = j
        else:
            back[t + 1] = t

    segs = []  # [start_frame, end_frame, pitch_midi]
    b = n
    while b > 0:
        a = int(back[b])
        if kind[b] >= 0:
            segs.append([a, b, int(states[kind[b]])])
        b = a
    segs.reverse()

    # Drop isolated micro-blips; fold short ±1-semitone scoops/ornaments into their longer neighbour
    min_f = max(1, int(round(min_dur / hop_s)))
    onset_frames = [int(round(o / hop_s)) for o in sorted(onsets)]
    near_onset = lambda f: any(abs(f - of) <= max(2, int(round(0.05 / hop_s))) for of in onset_frames)  # noqa: E731
    kept = []
    for k, seg in enumerate(segs):
        dur = seg[1] - seg[0]
        if dur >= min_f:
            kept.append(seg)
            continue
        prev = kept[-1] if kept and kept[-1][1] == seg[0] else None
        nxt = segs[k + 1] if k + 1 < len(segs) and segs[k + 1][0] == seg[1] else None
        # absorb short ornament into an adjacent ±1-semitone neighbour unless it starts a new syllable
        cands = [nb for nb in (prev, nxt) if nb is not None and abs(nb[2] - seg[2]) <= 1]
        if cands and not near_onset(seg[0]):
            target = max(cands, key=lambda nb: nb[1] - nb[0])
            if target is prev:
                prev[1] = seg[1]
            else:
                nxt[0] = seg[0]
        elif prev or nxt:
            # short note jumping >1 semitone: keep if it's on a syllable onset or >= 50 ms
            if near_onset(seg[0]) or dur * hop_s >= 0.05:
                kept.append(seg)

    # Merge identical adjacent pitches created by folding
    merged = []
    for seg in kept:
        if merged and merged[-1][2] == seg[2] and merged[-1][1] == seg[0]:
            merged[-1][1] = seg[1]
        else:
            merged.append(seg)

    # Split held notes that span multiple syllables (never split on the note's own first syllable)
    min_split_f = max(min_f, int(round(0.14 / hop_s)))
    lead_f = int(round(0.15 / hop_s))
    snap_r = max(1, int(round(0.05 / hop_s)))
    out = []
    for a, b, pitch in merged:
        inside = [of for of in onset_frames if a - lead_f <= of <= b - min_split_f]
        cuts = [a]
        for of in inside[1:]:
            if of - cuts[-1] >= min_split_f and b - of >= min_split_f:
                c = of
                if level is not None:
                    lo_f, hi_f = max(cuts[-1] + min_split_f, of - snap_r), min(b - min_split_f, of + snap_r)
                    if hi_f >= lo_f:
                        c = lo_f + int(np.argmin(level[lo_f:hi_f + 1]))
                cuts.append(c)
        if len(cuts) == 1:
            out.append({"t": round(a * hop_s, 3), "d": round((b - a) * hop_s, 3), "midi": pitch})
        else:
            for s0, s1 in zip(cuts, [*cuts[1:], b]):
                p = _best_pitch(m_clean[s0:s1], w[s0:s1], states, key_pen) if valid[s0:s1].any() else pitch
                out.append({"t": round(s0 * hop_s, 3), "d": round((s1 - s0) * hop_s, 3), "midi": p})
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
