"""Singing-trained lyrics-to-audio alignment (ETH Zurich `box_daliClean`, 7.2 MB).

Model architecture and checkpoint from https://github.com/tikick/LyricsAlignment
("Contrastive Lyrics Alignment with a Timestamp-Informed Loss").
"""
import functools
import os
import re
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CKPT_NAME = "box_daliClean"
CKPT_URL = f"https://raw.githubusercontent.com/tikick/LyricsAlignment/main/checkpoints/{CKPT_NAME}"
SR = 11025
N_FFT = 512
FREQ_BINS = N_FFT // 2 + 1
CONTEXT = 1
EMBED_DIM = 64
CHANNELS = 64
NUM_RCBS = 10
OFFSET = -0.04  # box_daliClean timestamps sit ~40 ms late relative to acoustic word starts

PHONEMES = [
    " ", "a", "b", "d", "e", "f", "h", "i", "iː", "j", "k", "l", "m", "n", "o", "oː", "p", "r", "s", "t",
    "uː", "v", "w", "x", "z", "æ", "æː", "ð", "ŋ", "ɐ", "ɐː", "ɑ", "ɑː", "ɔ", "ɔː", "ə", "ɚ", "ɛ", "ɜː",
    "ɡ", "ɪ", "ɫ", "ɬ", "ɹ", "ɾ", "ʃ", "ʊ", "ʌ", "ʒ", "ʔ", "̃", "θ", "ᵻ",
]
PHONEME2INT = {p: i for i, p in enumerate(PHONEMES)}
VOWELS = {
    "a", "e", "i", "iː", "o", "oː", "uː", "æ", "æː", "ɐ", "ɐː", "ɑ", "ɑː", "ɔ", "ɔː",
    "ə", "ɚ", "ɛ", "ɜː", "ɪ", "ʊ", "ʌ", "ᵻ", "̃",
}


class _RCB(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1)
        self.group_norm1 = nn.GroupNorm(1 if in_c == 1 else 4, in_c)
        self.group_norm2 = nn.GroupNorm(4, out_c)

    def forward(self, x):
        return x + self.conv2(F.relu(self.group_norm2(self.conv1(F.relu(self.group_norm1(x))))))


class _AudioEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.RCBs = nn.Sequential(_RCB(1, CHANNELS), *[_RCB(CHANNELS, CHANNELS) for _ in range(NUM_RCBS - 1)])
        self.conv1d = nn.Conv1d(CHANNELS, EMBED_DIM, kernel_size=FREQ_BINS)

    def forward(self, x):
        x = self.RCBs(x.unsqueeze(1)).permute(0, 3, 1, 2)
        b, t, c, f = x.shape
        x = self.conv1d(x.reshape(b * t, c, f)).reshape(b, t, EMBED_DIM).transpose(1, 2)
        return F.normalize(x, p=2, dim=1)


class _TextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding_layer = nn.Embedding(len(PHONEMES), EMBED_DIM)
        d = EMBED_DIM * (1 + 2 * CONTEXT)
        self.dense_layers = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, EMBED_DIM))

    def forward(self, x):
        return F.normalize(self.dense_layers(self.embedding_layer(x).reshape(x.shape[0], -1)), p=2, dim=1)


class _SimilarityModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.audio_encoder = _AudioEncoder()
        self.text_encoder = _TextEncoder()

    def forward(self, spec, tokens):
        return 0.5 * (torch.matmul(self.text_encoder(tokens), self.audio_encoder(spec)[0]) + 1.0)


@functools.lru_cache(maxsize=1)
def _espeak():
    import espeakng_loader
    os.environ["ESPEAK_DATA_PATH"] = espeakng_loader.get_data_path()
    from phonemizer.backend import EspeakBackend
    from phonemizer.backend.espeak.wrapper import EspeakWrapper

    EspeakWrapper.set_library(espeakng_loader.get_library_path())
    return EspeakBackend("en-us")


@functools.lru_cache(maxsize=2)
def _load_model(models_dir: Path):
    ckpt = models_dir / CKPT_NAME
    if not ckpt.exists():
        models_dir.mkdir(parents=True, exist_ok=True)
        tmp = ckpt.with_suffix(".tmp")
        urllib.request.urlretrieve(CKPT_URL, tmp)
        tmp.replace(ckpt)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = _SimilarityModel()
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict({k.replace(".module.", "."): v for k, v in sd.items()})
    return model.to(device).eval(), device


def _phonemize(words: list[str]) -> list[list[str]] | None:
    """Map words to lists of IPA phonemes in PHONEMES. None when most words are non-IPA (e.g. CJK)."""
    cleaned = [re.sub(r"[^\w']+", "", w).strip("'") for w in words]
    nonempty = [c or "a" for c in cleaned]
    raw = _espeak().phonemize(nonempty, strip=True)
    phowords, known = [], 0
    for orig, ipa in zip(cleaned, raw):
        if orig and "(" not in ipa:
            parts = [c for c in re.findall(r".ː?", ipa) if c in PHONEME2INT and c != " "]
        else:
            parts = []
        if parts:
            known += 1
        phowords.append(parts or ["ə"])
    if not words or known < 0.6 * len(words):
        return None
    return phowords


def _encode(phowords: list[list[str]]) -> list[list[int]]:
    seq = []
    for i, pw in enumerate(phowords):
        seq += pw
        if i + 1 < len(phowords):
            seq.append(" ")
    padded = [" "] * CONTEXT + seq + [" "] * CONTEXT
    ids = [PHONEME2INT[p] for p in padded]
    return [ids[i:i + 1 + 2 * CONTEXT] for i in range(len(ids) - 2 * CONTEXT)]


def _diagonal_align(S: np.ndarray):
    s_log = np.log(np.clip(S, 1e-12, 1.0))
    n_tok, n_fr = s_log.shape
    dp = np.full((n_tok + 1, n_fr + 1), -np.inf, dtype=np.float32)
    dp[0, :] = 0.0
    moved = np.zeros_like(dp, dtype=bool)
    for f in range(n_fr):
        stay = dp[1:, f]
        move = dp[:-1, f] + s_log[:, f]
        dp[1:, f + 1] = np.maximum(stay, move)
        moved[1:, f + 1] = stay < move
    spans, tok, end_f = [], n_tok - 1, n_fr - 1
    for f in range(n_fr - 1, -1, -1):
        if moved[tok + 1, f + 1]:
            spans.append((f, end_f))
            end_f = f - 1
            tok -= 1
    spans.reverse()
    return spans


def _line_mask(S: np.ndarray, line_lengths: list[int], token_spans: list[tuple[int, int]]) -> np.ndarray:
    """Soft temporal band around each line's first-pass center, preventing isolated words from drifting."""
    tok_dur, tol = 17, 108  # frames (~0.4s per phoneme, ~2.5s linear taper)
    mask = np.zeros_like(S)
    n_fr = S.shape[1]
    first = 0
    for i, length in enumerate(line_lengths):
        n = length + (1 if i + 1 < len(line_lengths) else 0)
        past = first + n
        center = token_spans[first + n // 2][0]
        ls = max(center - (n - 1) * tok_dur // 2, 0)
        le = min(center + (n + 1) * tok_dur // 2 + 1, n_fr)
        mask[first:past, ls:le] = 1.0
        ws, we = max(ls - tol, 0), ls
        if we > ws:
            mask[first:past, ws:we] = np.linspace(0, 1, tol)[tol - (we - ws):]
        ws, we = le, min(le + tol, n_fr)
        if we > ws:
            mask[first:past, ws:we] = np.linspace(1, 0, tol)[:we - ws]
        first = past
    return mask


def _syllable_starts_in_word(phoword: list[str], spans: list[tuple[int, int]], fps: float) -> list[float]:
    """Start time of the word plus any internal syllable onsets (new vowel clusters after the first)."""
    onsets = [max(0.0, spans[0][0] / fps + OFFSET)]
    seen_vowel, in_vowel = False, False
    for k, p in enumerate(phoword):
        is_v = p in VOWELS
        if is_v and not in_vowel:
            if seen_vowel:
                # prefer the consonant immediately preceding the vowel if it's not part of the first syllable
                start_idx = k - 1 if k >= 2 and phoword[k - 1] not in VOWELS else k
                onsets.append(max(0.0, spans[start_idx][0] / fps + OFFSET))
            seen_vowel = True
        in_vowel = is_v
    return onsets


def align_audio(audio_path: Path, lines: list[list[str]], models_dir: Path, anchors=None):
    """Align known lyric lines against an audio file (full mix preferred).

    anchors: optional list of (earliest_s, latest_s) or None per word (e.g. from Whisper exact
    matches). Applied as a gentle soft preference (0.7x outside the window) so ambiguous repeated
    choruses or vocalizations land on the right occurrence without overriding clear acoustic matches.
    Returns (words, syllable_onsets) where words is [{t, d, w, nl?}] and syllable_onsets is a
    sorted list of word + internal-syllable start times (s), or None when the lyrics cannot be
    phonemized or aligned against this audio.
    """
    import librosa

    flat = [(w, k == 0) for line in lines for k, w in enumerate(line)]
    if not flat:
        return None
    phowords = _phonemize([w for w, _ in flat])
    if phowords is None:
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y, _ = librosa.load(str(audio_path), sr=SR)
    if len(y) < N_FFT:
        return None
    duration = len(y) / SR
    wav = torch.from_numpy(y.astype(np.float32))
    window = torch.hann_window(N_FFT)
    spec = torch.log1p(torch.stft(wav, N_FFT, N_FFT // 2, N_FFT, window, center=True, return_complex=True).abs())[None]

    model, device = _load_model(models_dir)
    tokens = torch.tensor(_encode(phowords), dtype=torch.long, device=device)
    if spec.shape[2] < len(tokens):
        return None
    with torch.inference_mode():
        S = model(spec.to(device), tokens).cpu().numpy()
    fps = S.shape[1] / duration

    if anchors and len(anchors) == len(phowords):
        wmask = np.ones_like(S)
        pos = 0
        for win, pw in zip(anchors, phowords):
            if win is not None:
                lo = max(0, int(win[0] * fps))
                hi = min(S.shape[1], int(win[1] * fps))
                if hi > lo:
                    wmask[pos:pos + len(pw), :] = 0.7
                    wmask[pos:pos + len(pw), lo:hi] = 1.0
            pos += len(pw) + 1
        S = S * wmask

    # Line lengths in phonemes (including spaces between words inside a line)
    line_lengths, idx = [], 0
    for line in lines:
        line_lengths.append(sum(len(phowords[idx + k]) for k in range(len(line))) + len(line) - 1)
        idx += len(line)

    first_pass = _diagonal_align(S)
    spans = _diagonal_align(S * _line_mask(S, line_lengths, first_pass))

    words, syllable_onsets, pos, floor = [], [], 0, 0.0
    for (text_w, is_first), pw in zip(flat, phowords):
        w_spans = spans[pos:pos + len(pw)]
        t0 = max(floor, w_spans[0][0] / fps + OFFSET)
        t1 = max(t0 + 0.05, w_spans[-1][1] / fps + OFFSET)
        words.append({"t": round(t0, 3), "d": round(t1 - t0, 3), "w": text_w, **({"nl": True} if is_first else {})})
        syllable_onsets += _syllable_starts_in_word(pw, w_spans, fps)
        floor = t0 + 0.02
        pos += len(pw) + 1  # skip inter-word space token
    return words, sorted(syllable_onsets)
