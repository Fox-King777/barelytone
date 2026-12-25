// Pitch helpers shared by the app and its node tests.
const NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];

const FLATS = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B'];
const mod12 = n => ((n % 12) + 12) % 12;

export const noteName = (m, flats = false) => (flats ? FLATS : NAMES)[mod12(m)] + (Math.floor(m / 12) - 1);
export const hzToMidi = hz => 69 + 12 * Math.log2(hz / 440);
export const midiToHz = m => 440 * 2 ** ((m - 69) / 12);

// "F2", "c#4", "Bb3" -> MIDI number, or null when it is not a note name.
export function parseNote(s) {
  const r = /^([A-Ga-g])([#b]?)(-?\d)$/.exec(s.trim());
  if (!r) return null;
  const pc = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 }[r[1].toUpperCase()];
  return pc + (r[2] === '#') - (r[2] === 'b') + 12 * (+r[3] + 1);
}

export function transposeChord(label, semis, flats = false) {
  const root = label[1] === '#' ? label.slice(0, 2) : label[0];
  return (flats ? FLATS : NAMES)[mod12(NAMES.indexOf(root) + semis)] + label.slice(root.length);
}

// key: { tonic: 0-11, mode: 'major' | 'minor' } as estimated by the server.
// Keys whose signature is written in flats (F, Bb, Eb, Ab, Db major and their relative minors).
export function useFlats(key, semis = 0) {
  if (!key) return false;
  return [5, 10, 3, 8, 1].includes(mod12(key.tonic + semis + (key.mode === 'minor' ? 3 : 0)));
}

export const keyName = (key, semis = 0) =>
  (useFlats(key, semis) ? FLATS : NAMES)[mod12(key.tonic + semis)] + (key.mode === 'minor' ? ' minor' : ' major');

// Group word-timed lyrics into lines to sing: break on pauses, sentence ends and long runs.
// Real lyrics come with their own line breaks (w.nl marks the first word of a line).
export function lyricLines(words, gap = 0.8, max = 10) {
  const lines = [], real = words.some(w => w.nl);
  for (const w of words) {
    const cur = lines.at(-1), prev = cur?.words.at(-1);
    const newPhrase = prev && cur.words.length >= 3 && (/[.!?]$/.test(prev.w) || (/^[A-Z]/.test(w.w) && !/^I\b/.test(w.w)));
    const brk = real ? w.nl : w.t - (prev?.t + prev?.d) > gap || cur?.words.length >= max || newPhrase;
    if (!cur || brk) lines.push({ t: w.t, end: w.t + w.d, words: [w] });
    else { cur.words.push(w); cur.end = w.t + w.d; }
  }
  return lines;
}

// After a note was moved, resized or drawn by hand: it wins, and the notes it now overlaps are
// trimmed to make room (or dropped when less than minDur would be left). Returns notes sorted by time.
// A note may slide in: `slide` is how many semitones above (+) or below (-) its pitch it starts,
// gliding to the pitch over the first part of the note.
export const slideTime = n => Math.min(0.2, n.d / 2);

// The pitch (float MIDI) a note asks for at time t.
export function notePitch(n, t) {
  if (!n.slide) return n.midi;
  const k = Math.min(1, Math.max(0, (t - n.t) / slideTime(n)));
  return n.midi + n.slide * (1 - k);
}

export function fitNote(notes, edited, minDur = 0.05) {
  const a = edited.t, b = edited.t + edited.d, out = [edited];
  for (const n of notes) {
    if (n === edited) continue;
    const s = n.t, e = n.t + n.d;
    if (e <= a || s >= b) out.push(n);
    else if (s < a) { if (a - s >= minDur) out.push({ ...n, d: a - s }); }
    else if (e - b >= minDur) out.push({ ...n, t: b, d: e - b });
  }
  return out.sort((x, y) => x.t - y.t);
}

// Semitone shift (-12..12) that puts the most singing time inside [lo, hi]; the smallest shift wins ties.
export function bestShift(notes, lo, hi) {
  const outside = s => notes.reduce((sum, n) => sum + (n.midi + s < lo || n.midi + s > hi ? n.d : 0), 0);
  let best = 0, bestOut = outside(0);
  for (let k = 1; k <= 12 && bestOut > 0; k++) {
    for (const s of [-k, k]) {
      const out = outside(s);
      if (out < bestOut - 1e-9) { best = s; bestOut = out; }
    }
  }
  return { shift: best, outside: bestOut };
}

// YIN pitch detector. Returns Hz, or null for silence / unpitched input.
// Taking the first dip under the threshold (not the deepest) is what keeps it
// from reporting the octave below.
export function detectPitch(buf, sampleRate, fmin = 60, fmax = 1100) {
  const n = buf.length;
  let power = 0;
  for (let i = 0; i < n; i++) power += buf[i] * buf[i];
  if (Math.sqrt(power / n) < 0.01) return null;

  const maxLag = Math.min(Math.floor(sampleRate / fmin), n >> 1);
  const minLag = Math.max(2, Math.floor(sampleRate / fmax));
  const w = n - maxLag;
  const d = new Float32Array(maxLag + 1);
  let running = 0;
  d[0] = 1;
  for (let lag = 1; lag <= maxLag; lag++) {
    let sum = 0;
    for (let i = 0; i < w; i++) {
      const diff = buf[i] - buf[i + lag];
      sum += diff * diff;
    }
    running += sum;
    d[lag] = running ? (sum * lag) / running : 1;
  }
  for (let lag = minLag; lag < maxLag; lag++) {
    if (d[lag] < 0.15) {
      while (lag + 1 < maxLag && d[lag + 1] < d[lag]) lag++;
      const a = d[lag - 1], b = d[lag], c = d[lag + 1];
      const shift = a + c - 2 * b ? (a - c) / (2 * (a + c - 2 * b)) : 0;
      return sampleRate / (lag + shift);
    }
  }
  return null;
}
