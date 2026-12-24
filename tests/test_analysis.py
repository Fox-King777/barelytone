import numpy as np

from barelytone.analysis import beat_grid, chords_from_chroma, estimate_key, f0_to_notes


def test_beat_grid_fills_drumless_stretches():
    # beats every 20 frames, but only between 400 and 600 (drums enter late and leave early)
    grid = beat_grid(np.arange(400, 601, 20), total=1000, default_step=21)
    assert grid[0] == 0 and grid[-1] == 1000
    assert np.diff(grid).max() <= 30 and np.diff(grid).min() >= 10
    assert set(range(400, 601, 20)) <= set(grid.tolist())
    # no beats at all: even grid at the default step
    assert np.diff(beat_grid([], total=210, default_step=21)).tolist() == [21] * 10


def test_f0_to_notes_segments_and_drops_blips():
    nan = np.nan
    # 20 frames of A2 (with jitter), a gap, a 2-frame blip, 20 frames of C4
    midi = np.array([45.2] * 10 + [44.8] * 10 + [nan] * 5 + [70.0] * 2 + [nan] * 5 + [60.1] * 20)
    notes = f0_to_notes(midi, hop_s=0.02)
    assert [n["midi"] for n in notes] == [45, 60]
    assert notes[0]["t"] == 0 and abs(notes[0]["d"] - 0.4) < 0.05
    assert abs(notes[1]["t"] - 0.64) < 0.05


def test_chords_from_chroma_labels_and_merges():
    def triad(*pcs):
        v = np.full(12, 0.05)
        v[list(pcs)] = 1
        return v

    c, g, am = triad(0, 4, 7), triad(7, 11, 2), triad(9, 0, 4)
    chroma = np.stack([c, c, c, g, g, g, am, am, am], axis=1)
    chords = chords_from_chroma(chroma, np.arange(10) * 0.5)
    assert [ch["label"] for ch in chords] == ["C", "G", "Am"]
    assert chords[1]["t"] == 1.5 and chords[1]["d"] == 1.5


def _pcs(*pcs, floor=0.05):
    v = np.full(12, floor)
    v[list(pcs)] = 1
    return v


def _bass(pc):
    v = np.zeros(12)
    v[pc] = 1
    return v


def test_chords_beyond_triads():
    cols = [_pcs(0, 4, 7, 11), _pcs(2, 5, 9, 0), _pcs(7, 11, 2, 5), _pcs(7, 0, 2), _pcs(11, 2, 5)]
    chroma = np.stack([c for c in cols for _ in range(3)], axis=1)
    labels = [ch["label"] for ch in chords_from_chroma(chroma, np.arange(16) * 0.5)]
    assert labels == ["Cmaj7", "Dm7", "G7", "Gsus4", "Bdim"]


def test_bass_note_picks_the_root_of_ambiguous_chords():
    # A C E G is Am7 over an A bass; C D G is Csus2 over C and Gsus4 over G
    chroma = np.stack([_pcs(9, 0, 4, 7)] * 3 + [_pcs(0, 2, 7)] * 6, axis=1)
    bass = np.stack([_bass(9)] * 3 + [_bass(0)] * 3 + [_bass(7)] * 3, axis=1)
    labels = [ch["label"] for ch in chords_from_chroma(chroma, np.arange(10) * 0.5, bass)]
    assert labels == ["Am7", "Csus2", "Gsus4"]


def test_one_noisy_beat_does_not_change_the_chord_and_silence_has_none():
    c, f, quiet = _pcs(0, 4, 7), _pcs(5, 9, 0, floor=0.6), np.zeros(12)
    chroma = np.stack([c, c, f, c, c, quiet, quiet, c, c], axis=1)
    chords = chords_from_chroma(chroma, np.arange(10) * 0.5)
    assert [(ch["label"], ch["t"], ch["d"]) for ch in chords] == [("C", 0.0, 2.5), ("C", 3.5, 1.0)]


def test_estimate_key():
    # C major scale, tonic triad emphasised; then the same a minor third down in minor
    major = np.array([3, 0, 1, 0, 2, 1, 0, 2, 0, 1, 0, 1.0])
    assert estimate_key(major[:, None]) == {"tonic": 0, "mode": "major"}
    minor = np.array([3, 0, 1, 2, 0, 1, 0, 2, 1, 0, 1, 0.0])
    assert estimate_key(np.roll(minor, 9)[:, None]) == {"tonic": 9, "mode": "minor"}
