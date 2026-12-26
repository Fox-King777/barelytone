import numpy as np

from barelytone.align import _diagonal_align, _syllable_starts_in_word
from barelytone.analysis import (
    align_lyrics, beat_grid, chords_from_chroma, estimate_key, f0_to_notes, lyric_lines, lyrics_from_lrc,
    tuning_offset,
)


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


def test_notes_survive_vibrato_drift_and_slides():
    hop = 0.016
    t = np.arange(40) * hop
    vibrato = 60 + 0.7 * np.sin(2 * np.pi * 6 * t)  # wide vibrato around C4
    drift = np.full(25, 62.45) + np.tile([0.1, -0.1], 13)[:25]  # hovering on the D4/D#4 border
    slide = np.linspace(62.5, 67, 5)  # quick scoop up to G4
    held = np.full(30, 67.0)
    notes = f0_to_notes(np.concatenate([vibrato, drift, slide, held]), hop)
    assert [n["midi"] for n in notes] == [60, 62, 67]


def test_loudness_dip_splits_repeated_pitch():
    hop = 0.016
    midi = np.full(60, 60.0)
    loud = np.full(60, -10.0)
    loud[28:32] = -28.0  # crisp breath/consonant dip between two same-pitch notes
    notes = f0_to_notes(midi, hop, loudness_db=loud)
    assert len(notes) == 2 and all(n["midi"] == 60 for n in notes)


def test_key_penalty_pulls_borderline_pitch_in_key_but_keeps_steady_accidental():
    hop = 0.016
    key = {"tonic": 0, "mode": "major"}  # C major: C# (61) is out-of-key, C (60) is in-key
    borderline = np.full(30, 60.53)  # slightly closer to C# than C, should settle on C
    accidental = np.full(30, 61.0)  # clearly sung C#, must stay C#
    assert f0_to_notes(borderline, hop, key=key)[0]["midi"] == 60
    assert f0_to_notes(accidental, hop, key=key)[0]["midi"] == 61


def test_notes_split_at_syllable_onsets_and_fold_ornaments():
    hop = 0.016
    # Held pitch spanning two syllables splits at the second syllable, ignoring edge onsets
    notes = f0_to_notes(np.full(60, 57.0), hop, onsets=[0.02, 0.48, 0.94])
    assert len(notes) == 2 and all(n["midi"] == 57 for n in notes)
    assert abs(notes[1]["t"] - 0.48) <= hop

    # A single syllable whose timestamp sits slightly late into a note must NOT chip the front off
    single = f0_to_notes(np.full(60, 57.0), hop, onsets=[0.2])
    assert len(single) == 1

    # A brief 1-semitone scoop into a held note folds into the main note when not on a syllable onset
    scoop = np.concatenate([np.full(3, 59.0), np.full(30, 60.0)])
    folded = f0_to_notes(scoop, hop)
    assert len(folded) == 1 and folded[0]["midi"] == 60


def test_syllable_starts_in_word_handles_diphthongs_and_multisyllables():
    # "time" (t a ɪ m): diphthong a+ɪ is one vowel cluster -> 1 syllable
    assert np.allclose(_syllable_starts_in_word(["t", "a", "ɪ", "m"], [(10, 12), (12, 16), (16, 20), (20, 22)], fps=100.0), [0.06])
    # "moonlight" (m uː n l a ɪ t): two vowel clusters -> word start + 'l' consonant onset before second vowel
    starts = _syllable_starts_in_word(
        ["m", "uː", "n", "l", "a", "ɪ", "t"],
        [(100, 105), (105, 120), (120, 125), (125, 130), (130, 145), (145, 155), (155, 160)],
        fps=100.0,
    )
    assert len(starts) == 2 and abs(starts[0] - 0.96) < 1e-6 and abs(starts[1] - 1.21) < 1e-6


def test_diagonal_align_skips_gaps_and_soft_anchor_breaks_repetition_ties():
    # Two identical peaks (e.g. a repeated chorus) at frames 10 and 40 with a gap between them
    S = np.full((2, 60), 0.1, dtype=np.float32)
    S[0, 10] = S[1, 12] = 0.9
    S[0, 40] = S[1, 42] = 0.9
    # Soft 0.7x mask preferring frames [35, 50) picks the second repetition cleanly
    mask = np.full_like(S, 0.7)
    mask[:, 35:50] = 1.0
    spans = _diagonal_align(S * mask)
    assert [a for a, _ in spans] == [40, 42]
    # A strong unanchored match (0.9 vs 0.1) still beats a wrong soft window (0.9*0.7=0.63 > 0.1)
    S_unique = np.full((2, 60), 0.1, dtype=np.float32)
    S_unique[0, 10] = S_unique[1, 12] = 0.9
    assert [a for a, _ in _diagonal_align(S_unique * mask)] == [10, 12]


def test_lyric_lines_drops_section_headers_and_site_boilerplate():
    text = (
        "12 Contributors\n"
        "[Verse 1]\n"
        "Hello moonlight\n"
        "You might also like\n"
        "See Artist Live\n"
        "Get tickets as low as $42\n"
        "Goodnight world123Embed\n"
    )
    assert lyric_lines(text) == [["Hello", "moonlight"], ["Goodnight", "world"]]


def test_tuning_offset():
    sung = np.array([57.3, 59.28, np.nan, 61.33, 64.3, 57.31])
    assert tuning_offset(sung) == 0.3
    assert tuning_offset(np.array([np.nan])) == 0.0


def test_align_lyrics_fixes_misheard_words_and_keeps_timing():
    heard = [{"w": w, "t": i * 0.5, "d": 0.4} for i, w in enumerate(
        "You and my heartburn you had me enter its too high of a price".split())]
    text = "[Chorus]\nYou are my heartbeat, you had me at hello\nIt's too high of a price"
    words, match = align_lyrics(heard, text)
    assert " ".join(w["w"] for w in words) == "You are my heartbeat, you had me at hello It's too high of a price"
    assert [w["w"] for w in words if w.get("nl")] == ["You", "It's"]
    by = {w["w"]: w for w in words}
    assert by["my"]["t"] == 1.0 and by["heartbeat,"]["t"] == 1.5 and by["price"]["t"] == 6.5
    assert 3.5 <= by["at"]["t"] < by["hello"]["t"] < by["It's"]["t"] == 4.0
    assert all(a["t"] <= b["t"] for a, b in zip(words, words[1:]))
    assert match > 0.7


def test_align_lyrics_rejects_the_wrong_song_and_handles_cjk():
    heard = [{"w": w, "t": i * 0.5, "d": 0.4} for i, w in enumerate("never gonna give you up".split())]
    assert align_lyrics(heard, "Is this the real life\nIs this just fantasy")[1] < 0.3
    assert align_lyrics(heard, "") == ([], 0.0)
    words, match = align_lyrics([{"w": "月亮代表", "t": 1.0, "d": 2.0}, {"w": "我的心", "t": 3.0, "d": 1.5}], "月亮代表我的心")
    assert [w["w"] for w in words] == list("月亮代表我的心") and match == 1.0
    assert words[1]["t"] == 1.5 and words[4]["t"] == 3.0


def test_lyrics_from_lrc_spreads_words_over_each_line():
    words = lyrics_from_lrc("[00:10.00] We're no strangers\n[00:11.50]\n[00:12.00] to love\nnot a timed line", 30)
    assert [(w["w"], w["t"]) for w in words] == [("We're", 10.0), ("no", 10.5), ("strangers", 11.0), ("to", 12.0), ("love", 12.5)]
    assert [w["w"] for w in words if w.get("nl")] == ["We're", "to"]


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
