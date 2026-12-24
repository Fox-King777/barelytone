"""Song processing: source audio -> stems -> notes, lyrics, chords."""
import json
import logging
import re
import subprocess
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from .analysis import beat_grid, chords_from_chroma, estimate_key, f0_to_notes, tuning_offset

STEMS = ["lead", "backing", "drums", "bass", "other"]
MODELS = Path.home() / ".cache" / "barelytone" / "models"
KARAOKE_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"
SR, HOP = 22050, 512
F0_HOP = 256  # the pitch track is finer than the chord analysis: note starts land within ~12 ms
VERSION = 3  # analysis.json format; see upgrade()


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
    notes, f0 = transcribe_notes(y)
    analysis = {"v": VERSION, "duration": round(len(y) / SR, 3), **transcribe_notes(y)}
    step("Transcribing lyrics")
    words = transcribe_lyrics(y)
    analysis["words"] = transcribe_lyrics(y)
    step("Detecting chords")
    chords = detect_chords(d / "stems")
    analysis = {"duration": round(len(y) / SR, 3), "hop": HOP / SR, "notes": notes, "f0": f0, "words": words, "chords": chords}
    (d / "analysis.json").write_text(json.dumps(analysis))
    analysis["chords"], analysis["key"] = detect_chords(d / "stems")
    _write_json(d / "analysis.json", analysis)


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
    if analysis.get("v", 1) < 3:  # v3: Viterbi note segmentation
        import librosa

        analysis.update(transcribe_notes(librosa.load(d / "stems" / "lead.flac", sr=SR)[0]))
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
