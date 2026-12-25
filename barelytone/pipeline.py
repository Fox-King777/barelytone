"""Song processing: source audio -> stems -> notes, lyrics, chords."""
import json
import logging
import re
import subprocess
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from .analysis import (
    align_lyrics, beat_grid, chords_from_chroma, estimate_key, f0_to_notes, force_align_lyrics, lrc_windows,
    lyric_lines, lyrics_from_lrc, snap_to_onsets, tuning_offset,
)

STEMS = ["lead", "backing", "drums", "bass", "other"]
MODELS = Path.home() / ".cache" / "barelytone" / "models"
KARAOKE_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"
SR, HOP = 22050, 512
F0_HOP = 256  # the pitch track is finer than the chord analysis: note starts land within ~12 ms
VERSION = 4  # analysis.json format; see upgrade()
# Web lyrics are trusted over speech recognition. This floor only throws out search results that are
# plainly a different song (unrelated lyrics score under 0.1; the right song, even badly heard, 0.5+).
LYRICS_MIN_MATCH = 0.2
# Lyric timing. Speech recognition says roughly where each word is (it copes with quiet, breathy
# singing); the aligner then places the word within ANCHOR_SLACK seconds of that, on the sound itself.
ANCHOR_SLACK = 1.0
UNHEARD = -5.0  # a word the aligner scores below this was not heard by it: keep the rough position
STRETCHED = 0.6  # a word speech recognition makes longer than this probably has silence in front


def convert(upload: Path, out: Path):
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(upload), "-vn", "-ac", "2", "-ar", "44100", str(out)],
        check=True, capture_output=True,
    )


def download(url: str, d: Path) -> str:
    """Fetch audio for a URL into d/source.flac and return the track title."""
    from yt_dlp import YoutubeDL

    if urlparse(url).scheme not in ("http", "https"):
        raise ValueError("Only http(s) links are supported")
    opts = {
        "format": "bestaudio/best", "outtmpl": str(d / "source.%(ext)s"), "noplaylist": True, "quiet": True,
        "js_runtimes": {"deno": {}, "node": {}},  # YouTube needs a JS runtime; node is usually the one installed
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "flac"}],
    }
    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
    if "entries" in info:
        info = info["entries"][0]
    return info.get("title") or url


def separate(src: Path, out: Path, step):
    from audio_separator.separator import Separator

    out.mkdir(exist_ok=True)
    sep = Separator(output_dir=str(out), output_format="FLAC", model_file_dir=str(MODELS), log_level=logging.WARNING)
    step("Separating stems")
    sep.load_model("htdemucs.yaml")
    sep.separate(str(src), {"Vocals": "vocals", "Drums": "drums", "Bass": "bass", "Other": "other"})
    step("Splitting lead and backing vocals")
    sep.load_model(KARAOKE_MODEL)
    sep.separate(str(out / "vocals.flac"), {"Vocals": "lead", "Instrumental": "backing"})
    (out / "vocals.flac").unlink()
    missing = [s for s in STEMS if not (out / f"{s}.flac").exists()]
    if missing:
        raise RuntimeError(f"Separation did not produce: {missing}")


def transcribe_notes(y):
    """Lead vocal -> {notes, f0, hop, tuning}. Pitches are relative to the song's own tuning."""
    import librosa

    f0, _, _ = librosa.pyin(y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"), sr=SR, hop_length=F0_HOP)
    midi = librosa.hz_to_midi(f0)
    # separation leaves faint bleed that pyin happily tracks; ignore near-silent frames
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=F0_HOP)[0]
    n = min(len(midi), len(rms))
    midi = midi[:n]
    midi[rms[:n] < 0.03 * rms.max()] = np.nan
    tuning = tuning_offset(midi)
    midi -= tuning
    onsets = librosa.onset.onset_detect(y=y, sr=SR, hop_length=F0_HOP, units="time", delta=0.15)
    return {
        "notes": f0_to_notes(midi, F0_HOP / SR, onsets=onsets), "hop": F0_HOP / SR, "tuning": tuning,
        "f0": [None if np.isnan(m) else round(float(m), 2) for m in midi],
    }


def _get_json(url: str):
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": "lyrics-practice-tool"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.load(r)


def _lrclib(query: str):
    from urllib.parse import urlencode

    return [
        {"title": x.get("trackName") or "", "artist": x.get("artistName") or "", "duration": x.get("duration") or 0,
         "text": x["plainLyrics"], "synced": x.get("syncedLyrics") or "", "source": "lrclib.net"}
        for x in _get_json("https://lrclib.net/api/search?" + urlencode({"q": query})) if x.get("plainLyrics")
    ]


def _lyrics_ovh(query: str):
    from urllib.parse import quote

    out = []
    for hit in _get_json("https://api.lyrics.ovh/suggest/" + quote(query, safe="")).get("data", [])[:2]:
        title, artist = hit.get("title") or "", (hit.get("artist") or {}).get("name") or ""
        try:
            text = _get_json(f"https://api.lyrics.ovh/v1/{quote(artist, safe='')}/{quote(title, safe='')}").get("lyrics")
        except Exception:  # 404: this service does not have the song
            continue
        if text:
            out.append({"title": title, "artist": artist, "duration": hit.get("duration") or 0, "text": text, "synced": "", "source": "lyrics.ovh"})
    return out


def search_lyrics(query: str, limit: int = 8):
    """Look a song up in the free lyrics databases lrclib.net and lyrics.ovh. Sends only the search text.
    Raises when neither could be reached."""
    found, failures = [], 0
    for source in (_lrclib, _lyrics_ovh):
        try:
            found += source(query)[:limit - 2]  # leave room for the second service's results
        except Exception:
            failures += 1
    if failures == 2:
        raise ConnectionError("No lyrics service could be reached")
    return found[:limit]


def find_lyrics(title: str, heard: list):
    """Real lyrics for a song from the web: the text is trusted as is. What speech recognition
    heard only picks between the search results and rules out lyrics of a different song.

    Returns (candidate, info), or None when no lyrics for this song were found online.
    """
    query = " ".join(re.sub(r"[\(\[\{].*?[\)\]\}]", " ", title).replace("-", " ").replace("_", " ").split())
    if not query:
        return None
    try:
        candidates = search_lyrics(query, limit=6)
    except Exception:  # offline, or the services are down
        return None
    info = lambda c, **kw: {"source": c["source"], "title": c["title"], "artist": c["artist"], **kw}  # noqa: E731
    if heard:
        best = max(((align_lyrics(heard, c["text"])[1], c) for c in candidates), key=lambda r: r[0], default=None)
        if best and best[0] >= LYRICS_MIN_MATCH:
            return best[1], info(best[1])
        return None
    for c in candidates:  # nothing was heard to compare with: take the first result that carries timings
        if lyrics_from_lrc(c["synced"], 0):
            return {**c, "text": "\n".join(re.sub(r"^\s*\[[\d:.]+\]", "", line) for line in c["synced"].splitlines())}, info(c)
    return None


def lyric_emission(d: Path):
    """What the alignment model hears in the lead vocal: (frames x letters log-probabilities,
    {letter: column}, seconds per frame). Kept in alignment.npz so re-timing lyrics is instant.
    None when the model cannot be run here."""
    cache = d / "alignment.npz"
    if not cache.exists():
        try:
            import librosa
            import torch
            import torchaudio

            bundle = torchaudio.pipelines.MMS_FA  # 1.2 GB, downloaded on first use
            model = bundle.get_model(with_star=False).eval()
            y, _ = librosa.load(d / "stems" / "lead.flac", sr=bundle.sample_rate)
            chunk = 30 * bundle.sample_rate

            def run(device):
                model.to(device)
                with torch.inference_mode():
                    return np.concatenate([
                        torch.log_softmax(model(torch.from_numpy(y[i:i + chunk])[None].to(device))[0][0], -1).cpu().numpy()
                        for i in range(0, len(y), chunk) if len(y) - i >= 400
                    ])

            try:
                emission = run("mps" if torch.backends.mps.is_available() else "cpu")
            except RuntimeError:  # an operation the GPU backend lacks
                emission = run("cpu")
        except Exception:  # torchaudio missing, model download failed, empty stem
            logging.getLogger(__name__).exception("Lyric alignment model unavailable")
            return None
        tmp = d / "alignment.tmp.npz"
        np.savez_compressed(
            tmp, emission=emission.astype(np.float16), labels=np.array(bundle.get_labels(star=None)),
            frame_s=len(y) / bundle.sample_rate / len(emission),
        )
        tmp.replace(cache)
    z = np.load(cache)
    return z["emission"].astype(np.float32), {c: i for i, c in enumerate(z["labels"].tolist()) if i}, float(z["frame_s"])


def time_lyrics(d: Path, text: str, heard: list, notes: list, synced: str = "", duration: float = 0):
    """Word timings for lyrics whose text is known: forced alignment against the lead vocal, kept
    near where speech recognition heard each word (or inside its line's slot, for line-synced
    lyrics), then snapped to note starts. Returns (words, match): match (0..1, None when nothing
    was heard) is how much of the text speech recognition heard as written."""
    lines = lyric_lines(text)
    rough, match, exact = align_lyrics(heard, text, detail=True)
    if rough:
        # Speech recognition stretches the first word after a pause back over the silence (its end is
        # right, its start early), so the word may be anywhere in the span it was given.
        windows = [(w["t"] - ANCHOR_SLACK, max(w["t"] + ANCHOR_SLACK, w["t"] + w["d"])) if ok else None for w, ok in zip(rough, exact)]
    else:
        match, windows = None, synced and lrc_windows(synced, lines)
    emission = lyric_emission(d) if lines else None
    fitted = emission and force_align_lyrics(emission[0], emission[2], lines, emission[1], windows or None)
    if not fitted:  # no aligner here, or a script it cannot spell: the rough positions are all there is
        return rough or lyrics_from_lrc(synced, duration), match
    words, _, word_fits = fitted
    floor = 0.0
    for i, fit in enumerate(word_fits):
        if rough and exact[i] and fit < UNHEARD:
            words[i] = rough[i]
            if words[i]["d"] > STRETCHED:  # a stretched word: it is sung at the end of its span
                words[i].update(t=round(words[i]["t"] + words[i]["d"] - 0.35, 3), d=0.35)
        words[i]["t"] = floor = round(max(words[i]["t"], floor), 3)  # words keep their order
        floor += 0.02
    return snap_to_onsets(words, [n["t"] for n in notes]), match


def set_lyrics(d: Path, text: str):
    """Replace a song's lyrics with the given text, timed to the recording; empty text goes back
    to what speech recognition heard. Returns the updated analysis."""
    p = d / "analysis.json"
    analysis = json.loads(p.read_text())
    heard = analysis.get("heard", analysis["words"])
    if text.strip():
        words, match = time_lyrics(d, text, heard, analysis["notes"])
        if not words:
            raise ValueError("No lyrics found in that text" if not lyric_lines(text) else "These lyrics could not be timed to the recording")
        analysis.update(words=words, heard=heard, lyrics={"source": "pasted", **({} if match is None else {"match": match})})
    else:
        analysis.update(words=heard, heard=heard, lyrics={"source": "heard"})
    _write_json(p, analysis)
    return analysis


def transcribe_lyrics(y):
    import librosa

    try:
        import mlx_whisper
    except ImportError:  # not on Apple Silicon: songs still work, just without lyrics
        return []
    r = mlx_whisper.transcribe(
        librosa.resample(y, orig_sr=SR, target_sr=16000), path_or_hf_repo=WHISPER_MODEL,
        word_timestamps=True, condition_on_previous_text=False,
    )
    return [
        {"t": round(float(w["start"]), 3), "d": round(float(w["end"] - w["start"]), 3), "w": w["word"].strip()}
        for s in r["segments"] for w in s.get("words", [])
    ]


def detect_chords(stems: Path):
    """Chord labels and the song key, from the instrument and bass stems on the drum beat grid."""
    import librosa

    drums, _ = librosa.load(stems / "drums.flac", sr=SR)
    bass, _ = librosa.load(stems / "bass.flac", sr=SR)
    other, _ = librosa.load(stems / "other.flac", sr=SR)
    # The bass stays out of the harmony chroma: its overtones add major thirds that are not
    # being played (Bbm7 reads as Bbmaj7). It only votes for the root.
    chroma = librosa.feature.chroma_cqt(y=other, sr=SR, hop_length=HOP)
    bass_chroma = librosa.feature.chroma_cqt(y=bass, sr=SR, hop_length=HOP)
    _, beats = librosa.beat.beat_track(y=drums, sr=SR, hop_length=HOP)
    frames = beat_grid(beats, chroma.shape[1], default_step=0.5 * SR / HOP)
    sync = lambda x: librosa.util.sync(x, frames, aggregate=np.median, pad=False)  # noqa: E731
    level = lambda y: sync(librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP))[0]  # noqa: E731
    synced, synced_bass, loud, bass_loud = sync(chroma), sync(bass_chroma), level(other), level(bass)
    key = estimate_key(synced[:, loud >= 0.1 * loud.max()])
    synced[:, loud < 0.03 * loud.max()] = 0  # silence: no chord
    synced_bass[:, bass_loud < 0.1 * bass_loud.max()] = 0  # no bass playing: no vote
    chords = chords_from_chroma(synced, librosa.frames_to_time(frames, sr=SR, hop_length=HOP), synced_bass)
    return chords, key


def analyze(d: Path, step):
    import librosa

    y, _ = librosa.load(d / "stems" / "lead.flac", sr=SR)
    step("Transcribing vocal notes")
    analysis = {"v": VERSION, "duration": round(len(y) / SR, 3), **transcribe_notes(y)}
    step("Listening to the words")
    heard = transcribe_lyrics(y)
    step("Looking up the lyrics and timing them")
    analysis.update(_lyrics(d, heard, analysis["duration"], analysis["notes"]))
    step("Detecting chords")
    analysis["chords"], analysis["key"] = detect_chords(d / "stems")
    _write_json(d / "analysis.json", analysis)


def _lyrics(d: Path, heard: list, duration: float, notes: list) -> dict:
    """Lyrics from the web when they exist; what speech recognition heard is the fallback."""
    found = find_lyrics(json.loads((d / "meta.json").read_text()).get("title", ""), heard)
    if found:
        words, match = time_lyrics(d, found[0]["text"], heard, notes, found[0]["synced"], duration)
        if words:
            return {"words": words, "heard": heard, "lyrics": {**found[1], **({} if match is None else {"match": match})}}
    return {"words": heard, "heard": heard, "lyrics": {"source": "heard"}}


def save_edits(d: Path, notes: list | None, words: list | None):
    """Store hand-corrected guide notes and/or lyric timings. The automatic notes are kept
    beside them (auto_notes) so the corrections can be thrown away again."""
    p = d / "analysis.json"
    analysis = json.loads(p.read_text())
    if notes is not None:
        analysis.setdefault("auto_notes", analysis["notes"])
        analysis["notes"] = sorted(notes, key=lambda n: n["t"])
    if words is not None:
        analysis.setdefault("heard", analysis["words"])
        analysis["words"] = sorted(words, key=lambda w: w["t"])
    _write_json(p, analysis)


def _write_json(p: Path, data):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(p)


def upgrade(d: Path):
    """Bring a song analysed by an older version up to date (re-runs only what changed)."""
    p = d / "analysis.json"
    analysis = json.loads(p.read_text())
    if analysis.get("v", 1) < 2:  # v2: richer chords, song key
        analysis["chords"], analysis["key"] = detect_chords(d / "stems")
    if analysis.get("v", 1) < 3:  # v3: Viterbi note segmentation, lyrics looked up online
        import librosa

        fresh = transcribe_notes(librosa.load(d / "stems" / "lead.flac", sr=SR)[0])
        if "auto_notes" in analysis:  # the notes were corrected by hand: keep those
            analysis["auto_notes"] = fresh.pop("notes")
        analysis.update(fresh)
        analysis["heard"] = analysis["words"]
    if analysis.get("v", 1) < 4 and analysis.get("lyrics", {}).get("source", "heard") == "heard":
        # v4: web lyrics come first (two services, low bar); only a failed lookup keeps the transcription
        analysis.update(_lyrics(d, analysis.get("heard", analysis["words"]), analysis["duration"], analysis["notes"]))
    if analysis.get("v", 1) < VERSION:
        analysis["v"] = VERSION
        _write_json(p, analysis)


def render(src: Path, out: Path, semitones: int, speed: float):
    """Write a pitch-shifted / time-stretched copy of a stem (tempo and pitch are independent)."""
    import uuid

    from pedalboard import time_stretch
    from pedalboard.io import AudioFile

    with AudioFile(str(src)) as f:
        audio, sr = f.read(f.frames), f.samplerate
    audio = time_stretch(audio, sr, stretch_factor=speed, pitch_shift_in_semitones=semitones)
    out.parent.mkdir(exist_ok=True)
    tmp = out.with_name(f"{uuid.uuid4().hex}.tmp.flac")  # atomic: never serve a half-written file
    with AudioFile(str(tmp), "w", sr, audio.shape[0]) as f:
        f.write(audio)
    tmp.replace(out)
