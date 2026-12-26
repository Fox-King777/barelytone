"""Song processing: source audio -> stems -> chords/key, lyrics, notes."""
import functools
import json
import logging
import re
import subprocess
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from .align import align_audio
from .analysis import (
    align_lyrics, beat_grid, chords_from_chroma, estimate_key, f0_to_notes, lyric_lines, lyrics_from_lrc, tuning_offset,
)

STEMS = ["lead", "backing", "drums", "bass", "other"]
MODELS = Path.home() / ".cache" / "barelytone" / "models"
KARAOKE_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"
FASTER_WHISPER_MODEL = "large-v3-turbo"
SR, HOP = 22050, 512
VERSION = 5  # analysis.json format; see upgrade()
# Web lyrics are trusted over speech recognition. This floor only throws out search results that are
# plainly a different song (unrelated lyrics score under 0.1; the right song, even badly heard, 0.5+).
LYRICS_MIN_MATCH = 0.2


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


@functools.lru_cache(maxsize=1)
def _pitch_detector():
    from swift_f0 import SwiftF0

    return SwiftF0(spin=False)


def transcribe_notes(y, sr: int = SR, *, key=None, syllable_onsets=()):
    """Lead vocal -> {notes, f0, hop, tuning}. Pitches are relative to the song's own tuning."""
    import librosa
    from swift_f0 import FRAME_PERIOD

    peak = float(np.abs(y).max()) if len(y) else 0.0
    sig = y * (0.9 / peak) if peak > 1e-6 else y
    res = _pitch_detector().detect(sig, sr, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"))
    with np.errstate(divide="ignore", invalid="ignore"):
        midi = np.where(res.pitch_hz > 0, librosa.hz_to_midi(res.pitch_hz), np.nan)
    tuning = tuning_offset(midi[res.confidence >= 0.5])
    midi = midi - tuning
    notes = f0_to_notes(
        midi, FRAME_PERIOD, confidence=res.confidence, loudness_db=res.loudness_db,
        key=key, onsets=syllable_onsets,
    )
    f0 = [None if (c < 0.25 or np.isnan(m)) else round(float(m), 2) for m, c in zip(midi, res.confidence)]
    return {"notes": notes, "hop": FRAME_PERIOD, "tuning": tuning, "f0": f0}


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


def time_lyrics(d: Path, text: str, heard: list, synced: str = "", duration: float = 0):
    """Word timings + internal syllable onsets for known lyrics.

    Uses the singing-trained ETH aligner (`box_daliClean`) on the full mix when available (else
    the lead vocal), with gentle soft anchors from Whisper's exact word matches to prevent drift
    on repeated choruses or vocalizations. Falls back to Whisper alignment or LRC timestamps only
    when the text cannot be phonemized (e.g., CJK scripts) or alignment fails.
    Returns (words, match, syllable_onsets).
    """
    lines = lyric_lines(text)
    rough, match, exact = align_lyrics(heard, text, detail=True) if heard else ([], None, [])
    anchors = [
        (w["t"] - 3.0, max(w["t"] + 3.0, w["t"] + w["d"] + 1.0)) if ok else None
        for w, ok in zip(rough, exact)
    ] if rough else None
    audio = d / "source.flac" if (d / "source.flac").exists() else d / "stems" / "lead.flac"
    try:
        aligned = align_audio(audio, lines, MODELS, anchors=anchors) if lines and audio.exists() else None
    except Exception:
        logging.getLogger(__name__).exception("Lyric alignment failed; falling back to rough timings")
        aligned = None
    if aligned:
        words, syllable_onsets = aligned
        return words, match, syllable_onsets
    fallback = rough or lyrics_from_lrc(synced, duration)
    return fallback, match, [w["t"] for w in fallback]


def set_lyrics(d: Path, text: str):
    """Replace a song's lyrics with the given text, timed to the recording; empty text goes back
    to what speech recognition heard. Re-cuts notes using the new syllable onsets unless the user
    has hand-edited notes. Returns the updated analysis."""
    import librosa

    p = d / "analysis.json"
    analysis = json.loads(p.read_text())
    heard = analysis.get("heard", analysis["words"])
    if text.strip():
        words, match, syllable_onsets = time_lyrics(d, text, heard)
        if not words:
            raise ValueError("No lyrics found in that text" if not lyric_lines(text) else "These lyrics could not be timed to the recording")
        analysis.update(words=words, heard=heard, lyrics={"source": "pasted", **({} if match is None else {"match": match})})
    else:
        syllable_onsets = [w["t"] for w in heard]
        analysis.update(words=heard, heard=heard, lyrics={"source": "heard"})
    if "auto_notes" not in analysis and (d / "stems" / "lead.flac").exists():
        y, _ = librosa.load(d / "stems" / "lead.flac", sr=SR)
        analysis.update(transcribe_notes(y, key=analysis.get("key"), syllable_onsets=syllable_onsets))
    _write_json(p, analysis)
    return analysis


@functools.lru_cache(maxsize=1)
def _faster_whisper():
    import torch
    from faster_whisper import WhisperModel

    cuda = torch.cuda.is_available()
    return WhisperModel(
        FASTER_WHISPER_MODEL, device="cuda" if cuda else "cpu", compute_type="float16" if cuda else "int8",
        download_root=str(MODELS / "whisper"),
    )


def transcribe_lyrics(y):
    import librosa

    y16 = librosa.resample(y, orig_sr=SR, target_sr=16000).astype(np.float32)
    try:
        import mlx_whisper
    except ImportError:
        try:
            segs, _ = _faster_whisper().transcribe(y16, word_timestamps=True, condition_on_previous_text=False)
            return [
                {"t": round(float(w.start), 3), "d": round(float(w.end - w.start), 3), "w": w.word.strip()}
                for s in segs for w in (s.words or []) if w.word.strip()
            ]
        except ImportError:
            return []
    r = mlx_whisper.transcribe(y16, path_or_hf_repo=WHISPER_MODEL, word_timestamps=True, condition_on_previous_text=False)
    return [
        {"t": round(float(w["start"]), 3), "d": round(float(w["end"] - w["start"]), 3), "w": w["word"].strip()}
        for s in r["segments"] for w in s.get("words", []) if w["word"].strip()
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
    duration = round(len(y) / SR, 3)
    step("Detecting chords and key")
    chords, key = detect_chords(d / "stems")
    step("Listening to the words")
    heard = transcribe_lyrics(y)
    step("Looking up the lyrics and timing them")
    lyric_data, syllable_onsets = _lyrics(d, heard, duration)
    step("Transcribing vocal notes")
    analysis = {
        "v": VERSION, "duration": duration, "chords": chords, "key": key,
        **lyric_data, **transcribe_notes(y, key=key, syllable_onsets=syllable_onsets),
    }
    _write_json(d / "analysis.json", analysis)


def _lyrics(d: Path, heard: list, duration: float) -> tuple[dict, list[float]]:
    """Lyrics from the web when they exist; what speech recognition heard is the fallback."""
    found = find_lyrics(json.loads((d / "meta.json").read_text()).get("title", ""), heard)
    if found:
        words, match, syllable_onsets = time_lyrics(d, found[0]["text"], heard, found[0]["synced"], duration)
        if words:
            return {"words": words, "heard": heard, "lyrics": {**found[1], **({} if match is None else {"match": match})}}, syllable_onsets
    return {"words": heard, "heard": heard, "lyrics": {"source": "heard"}}, [w["t"] for w in heard]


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
    if analysis.get("v", 1) < 5:  # v5: SwiftF0 + key/syllable-aware DP; ETH singing aligner
        import librosa

        onsets = [w["t"] for w in analysis.get("words", [])]
        if "auto_notes" not in analysis and analysis.get("lyrics", {}).get("source", "heard") == "heard":
            lyric_data, onsets = _lyrics(d, analysis.get("heard", analysis["words"]), analysis["duration"])
            analysis.update(lyric_data)
        y, _ = librosa.load(d / "stems" / "lead.flac", sr=SR)
        fresh = transcribe_notes(y, key=analysis.get("key"), syllable_onsets=onsets)
        if "auto_notes" in analysis:  # the notes were corrected by hand: keep those
            analysis["auto_notes"] = fresh.pop("notes")
        analysis.update(fresh)
        analysis.setdefault("heard", analysis["words"])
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
