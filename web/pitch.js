// Pitch helpers shared by the app and its node tests.
const NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];

export const noteName = m => NAMES[((m % 12) + 12) % 12] + (Math.floor(m / 12) - 1);
export const hzToMidi = hz => 69 + 12 * Math.log2(hz / 440);
export const midiToHz = m => 440 * 2 ** ((m - 69) / 12);

// "F2", "c#4", "Bb3" -> MIDI number, or null when it is not a note name.
export function parseNote(s) {
  const r = /^([A-Ga-g])([#b]?)(-?\d)$/.exec(s.trim());
  if (!r) return null;
  const pc = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 }[r[1].toUpperCase()];
  return pc + (r[2] === '#') - (r[2] === 'b') + 12 * (+r[3] + 1);
}

export function transposeChord(label, semis) {
  const root = label[1] === '#' ? label.slice(0, 2) : label[0];
  return NAMES[(NAMES.indexOf(root) + semis + 120) % 12] + label.slice(root.length);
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
