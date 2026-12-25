"""How close are the automatic guide notes to notes written by people?

    uv run python scripts/score_notes.py                # vocadito + every hand-corrected library song
    uv run python scripts/score_notes.py --limit 5      # a quick look at the first five clips

References:
- vocadito: 40 solo singing clips with notes from two annotators (CC BY 4.0). Download
  https://zenodo.org/records/5557945/files/vocadito.zip and unzip it into
  ~/.cache/barelytone/datasets/vocadito. Scoring the annotators against each other shows the ceiling.
- library songs whose notes were corrected by hand in the app (they keep the automatic notes beside them).

A note counts as found when its start is within 50 ms of a reference note's start; "+ pitch" also
needs the same semitone (within 50 cents), "+ end" also an end within 20% of the note's length (at
least 50 ms). Each column is an F1 score: 100 means the two note lists agree completely.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
VOCADITO = Path.home() / ".cache" / "barelytone" / "datasets" / "vocadito"


def f1(est, ref, pitch=False, end=False):
    """est, ref: [(start, duration, float midi)]. One-to-one matching, closest starts first."""
    if not est or not ref:
        return 0.0
    pairs = sorted(
        (abs(e[0] - r[0]), i, j) for i, e in enumerate(est) for j, r in enumerate(ref)
        if abs(e[0] - r[0]) <= 0.05
        and (not pitch or abs(e[2] - r[2]) <= 0.5)
        and (not end or abs(e[0] + e[1] - r[0] - r[1]) <= max(0.05, 0.2 * r[1]))
    )
    used_e, used_r = set(), set()
    for _, i, j in pairs:
        if i not in used_e and j not in used_r:
            used_e.add(i)
            used_r.add(j)
    hits = len(used_e)
    return 200 * hits / (len(est) + len(ref))


def scores(est, ref):
    return [f1(est, ref), f1(est, ref, pitch=True), f1(est, ref, pitch=True, end=True)]


def vocadito_notes(track, annotator):
    with open(VOCADITO / "Annotations" / "Notes" / f"vocadito_{track}_notes{annotator}.csv") as f:
        return [(float(t), float(d), 69 + 12 * np.log2(float(hz) / 440)) for t, hz, d in csv.reader(f) if float(hz) > 0]


def transcribe(path):
    import librosa

    from barelytone import pipeline

    y, _ = librosa.load(path, sr=pipeline.SR)
    r = pipeline.transcribe_notes(y)
    return [(n["t"], n["d"], n["midi"] + r["tuning"]) for n in r["notes"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--limit", type=int, help="only the first N vocadito clips")
    args = ap.parse_args()
    row = lambda name, s: print(f"{name:34} start {s[0]:5.1f}   + pitch {s[1]:5.1f}   + end {s[2]:5.1f}")  # noqa: E731

    if (VOCADITO / "Audio").exists():
        tracks = sorted((int(p.stem.split("_")[1]) for p in (VOCADITO / "Audio").glob("vocadito_*.wav")))[:args.limit]
        app, people = [], []
        for t in tracks:
            a1, a2 = vocadito_notes(t, "A1"), vocadito_notes(t, "A2")
            est = transcribe(VOCADITO / "Audio" / f"vocadito_{t}.wav")
            app.append(np.mean([scores(est, a1), scores(est, a2)], axis=0))
            people.append(scores(a1, a2))
        print(f"vocadito, {len(tracks)} clips (mean over clips)")
        row("  app vs each annotator", np.mean(app, axis=0))
        row("  annotator 1 vs annotator 2", np.mean(people, axis=0))
    else:
        print(f"vocadito not found in {VOCADITO} (see the top of this file)")

    for p in sorted((ROOT / "library").glob("*/analysis.json")):
        a = json.loads(p.read_text())
        if a.get("auto_notes") and a["auto_notes"] != a["notes"]:
            as_tuples = lambda notes: [(n["t"], n["d"], n["midi"]) for n in notes]  # noqa: E731
            print(f"library song {p.parent.name} (hand-corrected, {len(a['notes'])} notes)")
            row("  stored automatic notes vs yours", scores(as_tuples(a["auto_notes"]), as_tuples(a["notes"])))


if __name__ == "__main__":
    main()
