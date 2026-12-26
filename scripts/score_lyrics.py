"""How close is the automatic lyric timing to word times marked by people?

    uv run python scripts/score_lyrics.py            # all 20 English JamendoLyrics + hand-corrected library songs
    uv run python scripts/score_lyrics.py --songs    # also print one line per song
    uv run python scripts/score_lyrics.py --limit 3  # only the first three songs

Reference: JamendoLyrics MultiLang, 20 English songs with hand-marked word starts and ends
(annotations MIT, songs Creative Commons). Get it with
    git clone --depth 1 https://github.com/f90/jamendolyrics ~/.cache/barelytone/datasets/jamendolyrics
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA = Path.home() / ".cache" / "barelytone" / "datasets" / "jamendolyrics"


def reference(name):
    """(lines of words, [(start, end, first word of a line?)])."""
    words = (DATA / "lyrics" / f"{name}.words.txt").read_text().split()
    with open(DATA / "annotations" / "words" / f"{name}.csv") as f:
        rows = [(float(r["word_start"]), float(r["word_end"]), not math.isnan(float(r["line_end"]))) for r in csv.DictReader(f)]
    if len(words) != len(rows):
        return None
    lines, cur, times, first = [], [], [], True
    for w, (start, end, last) in zip(words, rows):
        cur.append(w)
        times.append((start, end, first))
        if last:
            lines.append(cur)
            cur = []
        first = last
    if cur:
        lines.append(cur)
    return lines, times


def report(label, errs):
    start = np.array([x[0] for x in errs])
    end = np.array([x[1] for x in errs])
    first = np.array([x[2] for x in errs])
    a, f, ea = np.abs(start), np.abs(start[first]), np.abs(end)
    print(f"  {label} ({len(errs)} words)")
    print(f"    word starts: median error {np.median(a):.3f}s, mean {a.mean():.2f}s, within 0.1s {100 * (a < 0.1).mean():.0f}%, within 0.3s {100 * (a < 0.3).mean():.0f}%, typical direction {np.median(start):+.3f}s")
    print(f"    first word of a line: median error {np.median(f):.3f}s, within 0.3s {100 * (f < 0.3).mean():.0f}%, typical direction {np.median(start[first]):+.3f}s")
    print(f"    word ends: median error {np.median(ea):.3f}s, within 0.3s {100 * (ea < 0.3).mean():.0f}%, typical direction {np.median(end):+.3f}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--songs", action="store_true", help="also print one line per song")
    args = ap.parse_args()
    from barelytone import pipeline
    from barelytone.align import align_audio
    from barelytone.analysis import align_lyrics

    work = DATA.with_name("jamendolyrics-work")

    def anchors_for(heard, lines):
        if not heard:
            return None
        rough, _, exact = align_lyrics(heard, "\n".join(" ".join(l) for l in lines), detail=True)
        return [(w["t"] - 3.0, max(w["t"] + 3.0, w["t"] + w["d"] + 1.0)) if ok else None for w, ok in zip(rough, exact)] if rough else None

    if DATA.exists():
        with open(DATA / "JamendoLyrics.csv") as f:
            names = [Path(r["Filepath"]).stem for r in csv.DictReader(f) if r["Language"] == "English"][:args.limit]
        errs = []
        for name in names:
            ref = reference(name)
            if ref is None:
                print(f"  skipped {name}: its word list and its timings differ in length")
                continue
            lines, times = ref
            hp = work / name / "heard.json"
            heard = json.loads(hp.read_text()) if hp.exists() else []
            aligned = align_audio(DATA / "mp3" / f"{name}.mp3", lines, pipeline.MODELS, anchors=anchors_for(heard, lines))
            if not aligned or len(aligned[0]) != len(times):
                print(f"  skipped {name}: alignment length mismatch")
                continue
            song = [(w["t"] - s, w["t"] + w["d"] - e, first) for w, (s, e, first) in zip(aligned[0], times)]
            errs += song
            if args.songs:
                a = np.abs([x[0] for x in song])
                print(f"  {name[:40]:40} words {len(song):4}  median {np.median(a):.2f}s  within 0.3s {100 * (a < 0.3).mean():3.0f}%")
        print(f"JamendoLyrics, {len(names)} English songs")
        if errs:
            report("box_daliClean + soft Whisper anchors (full mix)", errs)
    else:
        print(f"JamendoLyrics not found in {DATA} (see the top of this file)")

    for p in sorted((ROOT / "library").glob("*/analysis.json")):
        a = json.loads(p.read_text())
        if not a.get("words") or a.get("lyrics", {}).get("source", "heard") == "heard":
            continue
        lines, cur, times = [], [], []
        for w in a["words"]:
            if w.get("nl") and cur:
                lines.append(cur)
                cur = []
            cur.append(w["w"])
            times.append((w["t"], w["t"] + w["d"], bool(w.get("nl"))))
        if cur:
            lines.append(cur)
        src = p.parent / "source.flac"
        audio = src if src.exists() else p.parent / "stems" / "lead.flac"
        aligned = align_audio(audio, lines, pipeline.MODELS, anchors=anchors_for(a.get("heard", []), lines))
        if aligned and len(aligned[0]) == len(times):
            song = [(w["t"] - s, w["t"] + w["d"] - e, first) for w, (s, e, first) in zip(aligned[0], times)]
            print(f"library song {p.parent.name} ({audio.name})")
            report("box_daliClean + soft Whisper anchors", song)


if __name__ == "__main__":
    main()
