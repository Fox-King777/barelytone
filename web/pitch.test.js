import assert from 'node:assert/strict';
import test from 'node:test';
import { detectPitch, hzToMidi, noteName, parseNote, transposeChord } from './pitch.js';

// A voice-like tone: fundamental plus stronger harmonics, the case that causes octave errors.
function tone(hz, sr = 48000, n = 2048) {
  const buf = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = (2 * Math.PI * hz * i) / sr;
    buf[i] = 0.2 * Math.sin(t) + 0.3 * Math.sin(2 * t) + 0.15 * Math.sin(3 * t);
  }
  return buf;
}

test('detects the right note and octave across a singing range', () => {
  for (const name of ['E2', 'F2', 'A2', 'D3', 'C4', 'D4', 'A4', 'C5', 'C6']) {
    const midi = parseNote(name);
    const hz = detectPitch(tone(440 * 2 ** ((midi - 69) / 12)), 48000);
    assert.ok(hz, `${name} not detected`);
    assert.ok(Math.abs(hzToMidi(hz) - midi) < 0.2, `${name} detected as ${noteName(Math.round(hzToMidi(hz)))}`);
  }
});

test('silence and noise give no pitch', () => {
  assert.equal(detectPitch(new Float32Array(2048), 48000), null);
  let seed = 1;
  const noise = Float32Array.from({ length: 2048 }, () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.5);
  assert.equal(detectPitch(noise, 48000), null);
});

test('note names and chords', () => {
  assert.equal(noteName(41), 'F2');
  assert.equal(noteName(60), 'C4');
  assert.equal(parseNote('F2'), 41);
  assert.equal(parseNote('Bb3'), 58);
  assert.equal(parseNote('H9'), null);
  assert.equal(transposeChord('Am', 3), 'Cm');
  assert.equal(transposeChord('C#', -2), 'B');
});
