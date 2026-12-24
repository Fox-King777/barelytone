"""Pure signal -> symbols helpers (no I/O), so they can be tested without models."""

import numpy as np
from scipy.signal import medfilt

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def f0_to_notes(midi, hop_s, min_dur=0.09):
    """Segment a per-frame pitch track (float MIDI, NaN = unvoiced) into notes."""
    # shortcut: semitone rounding + median filter, so wide vibrato and slides split
    # into several notes; upgrade to an HMM note tracker if the roll looks choppy.
    p = medfilt(np.nan_to_num(np.round(midi)), 5)
    notes, start = [], 0
    for i in range(1, len(p) + 1):
        if i == len(p) or p[i] != p[start]:
            if p[start] > 0 and (i - start) * hop_s >= min_dur:
                notes.append({"t": round(start * hop_s, 3), "d": round((i - start) * hop_s, 3), "midi": int(p[start])})
            start = i
    return notes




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
