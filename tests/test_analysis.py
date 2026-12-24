import numpy as np

from barelytone.analysis import beat_grid, chords_from_chroma, f0_to_notes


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

