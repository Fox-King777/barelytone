"""Song processing: source audio -> stems -> notes, lyrics, chords."""
import json
import logging
import re
import subprocess
import urllib.request
from html import unescape as html_unescape
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from .analysis import chords_from_chroma, f0_to_notes

STEMS = ["lead", "backing", "drums", "bass", "other"]
MODELS = Path.home() / ".cache" / "singbuddy" / "models"
KARAOKE_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"
SR, HOP = 22050, 512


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
    if urlparse(url).hostname == "open.spotify.com":
        # Spotify audio is DRM-protected: read the track name from the page and
        # take the matching audio from YouTube instead.
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        html = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", "replace")
        m = re.search(r"<title>(.*?)</title>", html, re.S)
        if not m:
            raise ValueError("Could not read the track name from Spotify")
        # "Title - Song, Lyrics, and Music Video by Artist | Spotify" -> "Title Artist"
        name = re.sub(r"\s*\|\s*Spotify\s*$", "", html_unescape(m.group(1)))
        name = re.sub(r" - [Ss]ong\b.*? by ", " ", name)
        url = f"ytsearch1:{name.strip()} audio"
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
    import librosa

    f0, _, _ = librosa.pyin(y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"), sr=SR, hop_length=HOP)
    midi = librosa.hz_to_midi(f0)
    # separation leaves faint bleed that pyin happily tracks; ignore near-silent frames
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0]
    n = min(len(midi), len(rms))
    midi = midi[:n]
    midi[rms[:n] < 0.03 * rms.max()] = np.nan
    return f0_to_notes(midi, HOP / SR), [None if np.isnan(m) else round(float(m), 2) for m in midi]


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
    import librosa

    drums, _ = librosa.load(stems / "drums.flac", sr=SR)
    harmonic = librosa.load(stems / "bass.flac", sr=SR)[0] + librosa.load(stems / "other.flac", sr=SR)[0]
    chroma = librosa.feature.chroma_cqt(y=harmonic, sr=SR, hop_length=HOP)
    _, beats = librosa.beat.beat_track(y=drums, sr=SR, hop_length=HOP)
    if len(beats) < 8:  # no usable drums: fall back to a half-second grid
        beats = np.arange(0, chroma.shape[1], int(0.5 * SR / HOP))
    frames = librosa.util.fix_frames(beats, x_min=0, x_max=chroma.shape[1])
    synced = librosa.util.sync(chroma, frames, aggregate=np.median, pad=False)
    return chords_from_chroma(synced, librosa.frames_to_time(frames, sr=SR, hop_length=HOP))


def analyze(d: Path, step):
    import librosa

    y, _ = librosa.load(d / "stems" / "lead.flac", sr=SR)
    step("Transcribing vocal notes")
    notes, f0 = transcribe_notes(y)
    step("Transcribing lyrics")
    words = transcribe_lyrics(y)
    step("Detecting chords")
    chords = detect_chords(d / "stems")
    analysis = {"duration": round(len(y) / SR, 3), "hop": HOP / SR, "notes": notes, "f0": f0, "words": words, "chords": chords}
    (d / "analysis.json").write_text(json.dumps(analysis))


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
