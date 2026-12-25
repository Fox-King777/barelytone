"""How close is the automatic lyric timing to word times marked by people?

    uv run python scripts/score_lyrics.py            # prepare any song not prepared yet, then score
    uv run python scripts/score_lyrics.py --limit 3  # only the first three songs

Reference: JamendoLyrics MultiLang, 20 English songs with hand-marked word starts and ends
(annotations MIT, songs Creative Commons). Get it with
    git clone --depth 1 https://github.com/f90/jamendolyrics ~/.cache/barelytone/datasets/jamendolyrics

Preparing a song is the slow part (stem separation, speech recognition, the alignment model) and is
kept in ~/.cache/barelytone/datasets/jamendolyrics-work, so scoring again after a code change takes seconds.
Each song goes through the same steps as a song added to the app, with the dataset's lyrics as the text.
"""
import argparse
import csv
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA = Path.home() / ".cache" / "barelytone" / "datasets" / "jamendolyrics"
WORK = DATA.with_name("jamendolyrics-work")


def reference(name):
    """(lyrics text with one line per sung line, [(start, end, first word of a line?)])."""
    words = (DATA / "lyrics" / f"{name}.words.txt").read_text().split()
    with open(DATA / "annotations" / "words" / f"{name}.csv") as f:
        rows = [(float(r["word_start"]), float(r["word_end"]), not math.isnan(float(r["line_end"]))) for r in csv.DictReader(f)]
    if len(words) != len(rows):
        return None
    text, times, first = "", [], True
    for w, (start, end, last) in zip(words, rows):
        text += w + ("\n" if last else " ")
        times.append((start, end, first))
        first = last
    return text, times


def prepare(name):
    import librosa

    from barelytone import pipeline

    d = WORK / name
    if (d / "heard.json").exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    print(f"  preparing {name} ...", flush=True)
    pipeline.convert(DATA / "mp3" / f"{name}.mp3", d / "source.flac")
    pipeline.separate(d / "source.flac", d / "stems", lambda _: None)
    for extra in [d / "source.flac", *(d / "stems" / f"{s}.flac" for s in pipeline.STEMS if s != "lead")]:
        extra.unlink(missing_ok=True)  # only the lead vocal is needed here
    y, _ = librosa.load(d / "stems" / "lead.flac", sr=pipeline.SR)
    (d / "notes.json").write_text(json.dumps(pipeline.transcribe_notes(y)["notes"]))
    pipeline.lyric_emission(d)
    (d / "heard.json").write_text(json.dumps(pipeline.transcribe_lyrics(y)))
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--songs", action="store_true", help="also print one line per song")
    args = ap.parse_args()
    if not DATA.exists():
        sys.exit(f"JamendoLyrics not found in {DATA} (see the top of this file)")
    from barelytone import pipeline
    from barelytone.analysis import align_lyrics

    with open(DATA / "JamendoLyrics.csv") as f:
        names = [Path(r["Filepath"]).stem for r in csv.DictReader(f) if r["Language"] == "English"][:args.limit]
    errs = {"app": [], "speech recognition only": []}  # (start error, end error, first word of a line?) per word
    for name in names:
        ref = reference(name)
        if ref is None:
            print(f"  skipped {name}: its word list and its timings differ in length")
            continue
        text, times = ref
        d = prepare(name)
        heard, notes = json.loads((d / "heard.json").read_text()), json.loads((d / "notes.json").read_text())
        for label, words in (("app", pipeline.time_lyrics(d, text, heard, notes)[0]), ("speech recognition only", align_lyrics(heard, text)[0])):
            if len(words) != len(times):
                print(f"  skipped {name} for '{label}': {len(words)} words timed, {len(times)} in the reference")
                continue
            song = [(w["t"] - s, w["t"] + w["d"] - e, first) for w, (s, e, first) in zip(words, times)]
            errs[label] += song
            if args.songs and label == "app":
                a = np.abs([x[0] for x in song])
                print(f"  {name[:40]:40} words {len(song):4}  median {np.median(a):.2f}s  within 0.3s {100 * (a < 0.3).mean():3.0f}%")
    print(f"JamendoLyrics, {len(names)} English songs")
    for label, e in errs.items():
        if not e:
            continue
        start, end, first = np.array([x[0] for x in e]), np.array([x[1] for x in e]), np.array([x[2] for x in e])
        a = np.abs(start)
        print(f"  {label} ({len(e)} words)")
        print(f"    word starts: median error {np.median(a):.3f}s, mean {a.mean():.2f}s, within 0.1s {100 * (a < 0.1).mean():.0f}%, within 0.3s {100 * (a < 0.3).mean():.0f}%, typical direction {np.median(start):+.3f}s")
        f = np.abs(start[first])
        print(f"    first word of a line: median error {np.median(f):.3f}s, within 0.3s {100 * (f < 0.3).mean():.0f}%, typical direction {np.median(start[first]):+.3f}s")
        print(f"    word ends: median error {np.median(np.abs(end)):.3f}s, within 0.3s {100 * (np.abs(end) < 0.3).mean():.0f}%, typical direction {np.median(end):+.3f}s")


if __name__ == "__main__":
    assert shutil.which("ffmpeg"), "ffmpeg is needed to read the dataset's mp3 files"
    main()
