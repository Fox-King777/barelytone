# Barelytone

A local practice tool for learning to sing a song. Give it an audio file or a YouTube link; it splits the song into stems, transcribes the vocal melody, lyrics and chords, and shows them on a piano roll with your live microphone pitch drawn on top.

![Barelytone screenshot](docs/screenshot.png)

## Setup & Run

On macOS or Linux, clone the repo and run the setup script:

```sh
git clone https://github.com/Fox-King777/barelytone.git
cd barelytone
./setup.sh
```

`setup.sh` checks for [uv](https://docs.astral.sh/uv/) and `ffmpeg` (installing them when Homebrew or `curl` is available), warns if neither `node` nor `deno` is installed (needed only for YouTube links), and sets up the Python environment with `uv sync`.

On Windows (or to set up manually), install [uv](https://docs.astral.sh/uv/), `ffmpeg` (`winget install Gyan.FFmpeg`), and optionally `node` or `deno`, then run `uv sync`.

Start Barelytone:

```sh
uv run python -m barelytone
```

This starts the server and opens <http://localhost:8765> in your browser (Chrome works best). Add a song by dropping an audio file on the page or pasting a YouTube link; it opens by itself when processing finishes. Use headphones when the mic is on, otherwise the mic hears the music.

The first song downloads about 800 MB of models to `~/.cache/barelytone` and `~/.cache/huggingface`. Processing a four-minute song takes roughly four minutes on an Apple Silicon Mac; after that it opens instantly from `library/`.

## What it does

- **Stems and mixer**: lead vocal, backing vocals, drums, bass, instruments, each with mute, solo and volume.
- **Piano roll**: vocal notes labelled with scientific pitch names (F2, C4), the singer's pitch curve behind them, lyrics underneath and chords on top, all on one time axis.
- **Lyrics**: the line being sung is shown large above the roll, word by word, with the next line under it. The real lyrics are looked up online (lrclib.net and lyrics.ovh) by song title and used as they are, then timed to the recording word by word (see below). What speech recognition heard is shown only as the fallback when no lyrics are found. **Fix lyrics** lets you search by title and artist, or paste or correct the lyrics yourself; applying them re-times them, which replaces any timing you dragged by hand.
- **Chords and key**: major, minor, 7, maj7, m7, sus2, sus4 and dim chords, plus the song's key; both follow the transposition and are spelled with flats in flat keys.
- **Live pitch**: your voice is drawn over the target line, blue when it matches the note in the right octave, muted red when it does not.
- **Key**: shift the whole song by semitones or octaves without changing tempo. **Target octave** moves only the notes and guide melody, for singing a song an octave away from the original singer.
- **Edit notes & lyrics** (`E`): fix the guide by hand. Drag a note to move it in time or pitch, drag its ends to resize, drag on empty space to draw a new one, select one and press Delete to remove it or the up/down arrows to change its pitch. Drag a lyric word along the bottom strip to retime it (hold Option/Alt to move its whole line), or drag the right end of the bar above it to change how long it lasts; click a word and press Delete to remove it; double-click a word to retype it, or an empty spot in the lyric strip to type new words there. Undo with Cmd/Ctrl+Z; edits save by themselves and the automatic notes can be restored.
- **Fit song to my range**: one button picks the key and target octave that put the most of the melody inside your range. Key, target octave and speed are remembered per song.
- **Practice**: A-B loop (buttons, shift-drag on the roll, or `L` to loop the current lyric line), a seek bar, pitch-preserving speed, a guide melody synth, your comfortable range shaded on the roll (notes outside it are outlined in dashed red), record a take and A/B it against the original vocal, and switch between three themes (**ORBIT**, **Dark**, **oto.**) in Setup (`⚙`).

Swipe sideways on the roll to scroll through the song and pinch to zoom. The original singer's pitch is drawn as a line over the notes.

Keys: space plays and pauses (wherever the focus is), left and right arrows seek five seconds, `E` toggles edit mode, `L` loops the current lyric line, `B` toggles the song library, `M` toggles the mixer, `?` opens the shortcuts guide, `Esc` clears the loop.

## How it works

| Step | Tool |
| --- | --- |
| Download | `yt-dlp` (YouTube links; Spotify is not supported because its audio is DRM-protected) |
| Stems | `audio-separator`: `htdemucs` for vocals/drums/bass/other, then a karaoke Mel-Roformer model to split lead from backing vocals |
| Notes | `SwiftF0` pitch track on the lead vocal, cut into notes by a confidence- and loudness-dip dynamic program over semitones with soft key-awareness, split across multi-syllable held pitches using the lyric alignment, relative to the recording's own tuning (`barelytone/analysis.py`) |
| Lyrics text | Real lyrics from lrclib.net / lyrics.ovh, or pasted text (with webpage boilerplate stripped). Whisper (`mlx-whisper` on Apple Silicon, `faster-whisper` elsewhere) picks between search results, rejects lyrics of a different song, provides soft alignment anchors, and is the text of last resort |
| Lyrics timing | Singing-trained contrastive alignment (`box_daliClean` from ETH's LyricsAlignment, 7.2 MB) against the full mix using `espeak-ng` IPA phonemes (`barelytone/align.py`), outputting whole words for the UI and internal syllable onsets for note cutting. Scripts outside its IPA vocabulary fall back to `mlx-whisper` / LRC timings |
| Chords | beat-synced chroma of the instrument stem matched against chord templates, with the bass stem voting for the root and Viterbi smoothing; key by Krumhansl-Schmuckler profiles |
| Key and speed | Rubber Band via `pedalboard`, rendered on the server per stem and cached in `library/<id>/renders/` |

The frontend in `web/` is plain JavaScript with no build step.

## Tests

```sh
uv run python -m pytest
node --test web/*.test.js
```

## Limits

- The first time you use a new key or speed for a song it takes about 15 seconds to render; after that it is cached. Each cached variant is roughly 80 MB.
- Lyrics and chords are machine transcriptions and will have mistakes. Chords have no slash chords, 9ths or augmented chords. Songs processed by an older version are re-analysed the first time they are opened (about a minute).
- Lyric timing downloads a 7.2 MB singing-trained alignment model (`box_daliClean`) on first use. Non-IPA scripts (such as CJK) fall back to speech-recognition timings (or line timestamps). Lyrics that do not match what is sung (a chorus written once but sung three times, unscripted ad-libs, or a skipped verse) can drift around the difference; drag those words in edit mode.
- Songs processed before forced alignment keep their old lyric timing until you open **Fix lyrics** and press **Use these lyrics**.
- Looking up lyrics sends the song title (the file name or video title) to lrclib.net and lyrics.ovh. Nothing else leaves your machine.
- Downloading from YouTube is for personal practice use; check that it is allowed where you are.
