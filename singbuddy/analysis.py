"""Pure signal -> symbols helpers (no I/O), so they can be tested without models."""
import numpy as np
from scipy.ndimage import uniform_filter1d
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


def chords_from_chroma(chroma, bounds):
    """Label each chroma column (12 x N, one per beat) with a major/minor triad.

    bounds: N+1 segment boundary times in seconds.
    """
    # shortcut: 24 triad templates only (no 7ths/sus/no-chord), upgrade to a trained
    # chord model if the labels are not good enough to play along to.
    triads = [(0, 4, 7), (0, 3, 7)]
    templates = np.zeros((24, 12))
    for q, triad in enumerate(triads):
        for root in range(12):
            templates[q * 12 + root, [(root + i) % 12 for i in triad]] = 1
    unit = chroma / (np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-9)
    scores = uniform_filter1d(templates @ unit, 3, axis=1, mode="nearest")
    idx = scores.argmax(axis=0)
    chords = []
    for i, k in enumerate(idx):
        label = NAMES[k % 12] + ("m" if k >= 12 else "")
        if chords and chords[-1]["label"] == label:
            chords[-1]["d"] = round(float(bounds[i + 1]) - chords[-1]["t"], 3)
        else:
            chords.append({"t": round(float(bounds[i]), 3), "d": round(float(bounds[i + 1] - bounds[i]), 3), "label": label})
    return chords
