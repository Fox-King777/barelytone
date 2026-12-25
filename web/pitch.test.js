import assert from 'node:assert/strict';
import test from 'node:test';
import { bestShift, detectPitch, fitNote, hzToMidi, keyName, lyricLines, noteName, notePitch, parseNote, slideTime, transposeChord, useFlats } from './pitch.js';

test('a note with a slide glides from its start pitch to its own', () => {
  const plain = { t: 1, d: 1, midi: 60 }, scoop = { t: 1, d: 1, midi: 60, slide: -2 }, short = { t: 1, d: 0.1, midi: 60, slide: 3 };
  assert.equal(notePitch(plain, 1.05), 60);
  assert.equal(notePitch(scoop, 1), 58);
  assert.equal(notePitch(scoop, 1.1), 59); // halfway through the 0.2 s slide
  assert.equal(notePitch(scoop, 1.5), 60);
  assert.equal(slideTime(short), 0.05); // never more than half the note
  assert.ok(Math.abs(notePitch(short, 1.025) - 61.5) < 1e-9);
});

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
  assert.equal(transposeChord('A#m7', 0, true), 'Bbm7');
  assert.equal(transposeChord('G#maj7', 1), 'Amaj7');
  assert.equal(transposeChord('Dsus4', -1, true), 'Dbsus4');
  assert.equal(noteName(58, true), 'Bb3');
});

test('key names are spelled the way the key is written', () => {
  const ab = { tonic: 8, mode: 'major' }, gsm = { tonic: 8, mode: 'minor' };
  assert.equal(keyName(ab), 'Ab major');
  assert.equal(useFlats(ab), true);
  assert.equal(keyName(ab, -1), 'G major');
  assert.equal(useFlats(ab, -1), false);
  assert.equal(keyName(gsm), 'G# minor');
  assert.equal(keyName(gsm, -3), 'F minor');
  assert.equal(useFlats(null), false);
});

test('lyrics are grouped into lines at pauses and sentence starts', () => {
  const text = ['I', 'have', 'packed', 'my', 'bags,', "it's", 'on', 'your', 'command', 'Will', 'you', 'call', 'me', 'back?', 'Why', 'so', 'fair'];
  const words = text.map((w, i) => ({ w, t: i * 0.4 + (i >= 14 ? 3 : 0), d: 0.3 }));
  const lines = lyricLines(words).map(l => l.words.map(w => w.w).join(' '));
  assert.deepEqual(lines, ["I have packed my bags, it's on your command", 'Will you call me back?', 'Why so fair']);
  assert.equal(lyricLines(words)[1].t, 3.6);
  assert.deepEqual(lyricLines([]), []);
  // real lyrics: only their own line breaks count, whatever the pauses and capitals say
  const real = words.map((w, i) => ({ ...w, ...(i % 6 === 0 ? { nl: true } : {}) }));
  assert.deepEqual(lyricLines(real).map(l => l.words.length), [6, 6, 5]);
});

test('an edited note trims the notes it overlaps', () => {
  const n = (t, d, midi) => ({ t, d, midi });
  const before = n(0, 1, 60), inside = n(1.2, 0.2, 62), after = n(1.4, 1, 64), far = n(3, 1, 65);
  const edited = n(0.6, 1, 61); // covers 0.6-1.6
  const out = fitNote([before, inside, after, far, edited], edited);
  assert.deepEqual(out.map(x => [x.t, +x.d.toFixed(2), x.midi]), [[0, 0.6, 60], [0.6, 1, 61], [1.6, 0.8, 64], [3, 1, 65]]);
  assert.equal(out[1], edited); // the edited note keeps its identity (it stays selected)
  assert.equal(fitNote([n(0.58, 1.2, 60), edited], edited).length, 1); // a 20 ms stub is dropped
});

test('bestShift finds the smallest transposition into a range', () => {
  const notes = [60, 64, 67, 72].map(midi => ({ midi, d: 1 })); // C4-C5
  assert.deepEqual(bestShift(notes, 41, 62), { shift: -10, outside: 0 }); // F2-D4: top note C5 -> D4
  assert.deepEqual(bestShift(notes, 55, 74), { shift: 0, outside: 0 });
  assert.equal(bestShift(notes, 60, 64).outside, 2); // range too narrow: best effort
});
