# SingBuddy

A local practice tool for learning to sing a song. Give it an audio file or a YouTube / Spotify link; it splits the song into stems, transcribes the vocal melody, lyrics and chords, and shows them on a piano roll with your live microphone pitch drawn on top.

## Run

Needs [uv](https://docs.astral.sh/uv/), `ffmpeg` (`brew install ffmpeg`) and, for YouTube links, `node` or `deno`.

```sh
uv run uvicorn singbuddy.server:app --port 8765
```

Open <http://localhost:8765> in Chrome and use headphones when the mic is on, otherwise the mic hears the music.

The first song downloads about 2 GB of models to `~/.cache/singbuddy` and `~/.cache/huggingface`. Processing a four-minute song takes roughly five minutes on an Apple Silicon Mac; after that it opens instantly from `library/`.

## What it does

- **Stems and mixer**: lead vocal, backing vocals, drums, bass, instruments, each with mute, solo and volume.
- **Piano roll**: vocal notes labelled with scientific pitch names (F2, C4), the singer's pitch curve behind them, lyrics underneath and chords on top, all on one time axis.
- **Live pitch**: your voice is drawn over the target line, green when it matches the note in the right octave, yellow when it does not.
- **Key**: shift the whole song by semitones or octaves without changing tempo. **Target octave** moves only the notes and guide melody, for singing a song an octave away from the original singer.
- **Practice**: A-B loop (buttons, or shift-drag on the roll), pitch-preserving speed, a guide melody synth, your comfortable range shaded on the roll (notes outside it turn orange), record a take and A/B it against the original vocal.

Keys: space plays and pauses, left and right arrows seek five seconds.

## How it works

| Step | Tool |
| --- | --- |
| Download | `yt-dlp`. Spotify audio is DRM-protected, so a Spotify link is resolved to its title and the audio comes from the top YouTube match. |
| Stems | `audio-separator`: `htdemucs` for vocals/drums/bass/other, then a karaoke Mel-Roformer model to split lead from backing vocals |
| Notes | `librosa.pyin` pitch track on the lead vocal, segmented into notes (`singbuddy/analysis.py`) |
| Lyrics | `mlx-whisper` word timestamps on the lead vocal (Apple Silicon only; elsewhere songs load without lyrics) |
| Chords | beat-synced chroma matched against major/minor triads |
| Key and speed | Rubber Band via `pedalboard`, rendered on the server per stem and cached in `library/<id>/renders/` |

The frontend in `web/` is plain JavaScript with no build step.

## Tests

```sh
uv run python -m pytest
node --test web/pitch.test.js
```

## Limits

- The first time you use a new key or speed for a song it takes about 15 seconds to render; after that it is cached. Each cached variant is roughly 80 MB.
- Lyrics and chords are machine transcriptions and will have mistakes. Chords are major/minor triads only.
- Downloading from YouTube is for personal practice use; check that it is allowed where you are.
