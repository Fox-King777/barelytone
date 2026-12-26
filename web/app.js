import { bestShift, detectPitch, fitNote, hzToMidi, keyName, lyricLines, midiToHz, noteName, parseNote, transposeChord, useFlats } from './pitch.js';
import { DEFAULT_THEME, THEME_NAMES, getTheme, glintState, liveTargetMidi, noteSweepFraction, pitchState } from './themes.js';

const $ = id => document.getElementById(id);
const STEMS = ['lead', 'backing', 'drums', 'bass', 'other'];
const LABELS = { lead: 'Lead vocal', backing: 'Backing vocals', drums: 'Drums', bass: 'Bass', other: 'Instruments', guide: 'Guide melody', take: 'My take' };
const SUNG_RATE = 40; // sung-pitch samples kept per second of song
let PPS = 110; // piano roll pixels per second (pinch on the roll to zoom)
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const fmt = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
const store = (k, fallback) => { try { return localStorage.getItem(k) ?? fallback; } catch { return fallback; } };
const save = (k, v) => { try { localStorage.setItem(k, v); } catch { /* private mode: settings just don't persist */ } };
const reducedMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

const ctx = new AudioContext();
const S = {
  song: null, an: null, semis: 0, octave: 0, speed: 1,
  pos: 0, playing: false, t0: 0, p0: 0, sources: [],
  loop: null, pendingA: null, recording: false, sung: null,
  theme: DEFAULT_THEME, activeWordIdx: -1, activeNote: null, onset: null, cursorMidi: null,
  range: [parseNote(store('lo', 'F2')) ?? 41, parseNote(store('hi', 'D4')) ?? 62],
};

// ---------- theme, drawers, popovers & help ----------
function applyTheme(name) {
  const valid = THEME_NAMES.includes(name) ? name : DEFAULT_THEME;
  S.theme = valid;
  document.documentElement.dataset.theme = valid;
  document.querySelectorAll('[data-theme-choice]').forEach(b => {
    b.setAttribute('aria-pressed', b.dataset.themeChoice === valid);
  });
  save('theme', valid);
}
document.querySelectorAll('[data-theme-choice]').forEach(b => {
  b.onclick = () => applyTheme(b.dataset.themeChoice);
});
applyTheme(store('theme', DEFAULT_THEME));

function setLibraryOpen(open, persist = true) {
  $('libraryDrawer').classList.toggle('collapsed', !open);
  $('libraryDrawer').inert = !open;
  $('libraryToggle').setAttribute('aria-expanded', open);
  $('libraryToggle').setAttribute('aria-pressed', open);
  if (persist) save('ui:library', open ? '1' : '0');
}
$('libraryToggle').onclick = () => setLibraryOpen($('libraryDrawer').classList.contains('collapsed'));
{
  const saved = store('ui:library', null);
  const startOpen = saved != null ? saved === '1' : !location.hash.slice(1);
  setLibraryOpen(startOpen, false);
}

function setMixerOpen(open, persist = true) {
  $('mixerDrawer').classList.toggle('collapsed', !open);
  $('mixerDrawer').inert = !open;
  $('mixerToggle').setAttribute('aria-expanded', open);
  $('mixerToggle').setAttribute('aria-pressed', open);
  $('mixerToggle').textContent = open ? 'Mixer ▴' : 'Mixer ▾';
  if (persist) save('ui:mixer', open ? '1' : '0');
}
$('mixerToggle').onclick = () => setMixerOpen($('mixerDrawer').classList.contains('collapsed'));
setMixerOpen(store('ui:mixer', '0') === '1', false);

function setSetupOpen(open) {
  $('setupPopover').hidden = !open;
  $('setupToggle').setAttribute('aria-expanded', open);
  $('setupToggle').setAttribute('aria-pressed', open);
}
$('setupToggle').onclick = e => { e.stopPropagation(); setSetupOpen($('setupPopover').hidden); };
document.addEventListener('pointerdown', e => {
  if (!$('setupPopover').hidden && !$('setupPopover').contains(e.target) && !$('setupToggle').contains(e.target)) setSetupOpen(false);
});

const helpDlg = $('helpDialog');
function openHelp(sectionId) {
  setSetupOpen(false);
  if (!helpDlg.open) helpDlg.showModal();
  if (sectionId) $(sectionId)?.scrollIntoView({ behavior: reducedMotion() ? 'auto' : 'smooth', block: 'start' });
}
$('helpToggle').onclick = () => (helpDlg.open ? helpDlg.close() : openHelp());
$('helpClose').onclick = () => helpDlg.close();
helpDlg.addEventListener('click', e => { if (e.target === helpDlg) helpDlg.close(); });
$('editTips').onclick = () => openHelp('helpEditSection');

// ---------- mixer ----------
const ch = {};
for (const name of [...STEMS, 'guide', 'take']) {
  const gain = new GainNode(ctx);
  gain.connect(ctx.destination);
  ch[name] = { gain, vol: 1, mute: name === 'guide' || name === 'take', solo: false, buffer: null };
  const el = document.createElement('div');
  el.className = 'ch';
  el.hidden = name === 'take';
  el.innerHTML = `<span>${LABELS[name]}</span>
    <button data-t="mute" aria-label="Mute ${LABELS[name]}">M</button>
    <button data-t="solo" aria-label="Solo ${LABELS[name]}">S</button>
    <input type="range" min="0" max="1.5" step="0.01" value="1" aria-label="${LABELS[name]} volume">`;
  el.addEventListener('click', e => {
    const t = e.target.dataset.t;
    if (t) { ch[name][t] = !ch[name][t]; applyMix(); }
  });
  el.querySelector('input').addEventListener('input', e => { ch[name].vol = +e.target.value; applyMix(); });
  ch[name].el = el;
  $('mixer').append(el);
}

function applyMix() {
  const anySolo = Object.values(ch).some(c => c.solo);
  for (const c of Object.values(ch)) {
    c.gain.gain.setTargetAtTime(c.mute || (anySolo && !c.solo) ? 0 : c.vol, ctx.currentTime, 0.01);
    c.el.querySelector('[data-t=mute]').setAttribute('aria-pressed', c.mute);
    c.el.querySelector('[data-t=solo]').setAttribute('aria-pressed', c.solo);
  }
  $('ab').textContent = `A/B: ${ch.take.mute ? 'original' : 'my take'}`;
}

// Guide melody: one soft oscillator steered from the playhead each frame, so it
// follows seeks, loops, speed and transposition without any note scheduling.
const guideOsc = new OscillatorNode(ctx, { type: 'triangle' });
const guideEnv = new GainNode(ctx, { gain: 0 });
guideOsc.connect(new BiquadFilterNode(ctx, { type: 'lowpass', frequency: 1800 })).connect(guideEnv).connect(ch.guide.gain);
guideOsc.start();

// ---------- library ----------
let pollTimer;
async function refresh() {
  const songs = await (await fetch('/api/songs')).json();
  $('songCount').textContent = `${songs.length} ${songs.length === 1 ? 'song' : 'songs'}`;
  $('songs').replaceChildren(...songs.map(song => {
    const li = document.createElement('li');
    const open = document.createElement('button');
    open.className = `song ${song.status}${S.song?.id === song.id ? ' current' : ''}`;
    const title = document.createElement('b');
    title.textContent = song.title;
    const sub = document.createElement('small');
    sub.textContent = song.status === 'ready' ? '' : song.status === 'error' ? `Failed: ${song.step}` : `${song.step}…`;
    open.append(title, sub);
    open.disabled = song.status !== 'ready';
    open.onclick = () => loadSong(song);
    const del = document.createElement('button');
    del.textContent = '×';
    del.setAttribute('aria-label', `Delete ${song.title}`);
    del.disabled = song.status === 'processing';
    del.onclick = async () => {
      if (!confirm(`Delete "${song.title}" and its stems?`)) return;
      await fetch(`/api/songs/${song.id}`, { method: 'DELETE' });
      refresh();
    };
    li.append(open, del);
    return li;
  }));
  // the open song lives in the URL, so a reload (or bookmark) comes back to it
  const linked = !S.song && songs.find(s => s.status === 'ready' && s.id === location.hash.slice(1));
  // a song added in this session opens by itself once it is processed
  const added = songs.find(s => s.id === S.autoOpen);
  if (added?.status === 'error') S.autoOpen = null;
  const open = added?.status === 'ready' && !S.playing ? added : linked;
  if (open) { S.autoOpen = null; loadSong(open); }
  clearTimeout(pollTimer);
  if (songs.some(s => s.status === 'processing')) pollTimer = setTimeout(refresh, 2000);
}

const status = (msg, opts = {}) => {
  $('status').textContent = msg;
  $('statusBar').hidden = !msg;
  $('statusBar').dataset.severity = opts.error ? 'error' : 'info';
};
$('statusDismiss').onclick = () => status('');

async function addSong(field, value) {
  const body = new FormData();
  body.append(field, value);
  status('Adding…');
  const r = await fetch('/api/songs', { method: 'POST', body });
  const meta = await r.json().catch(() => ({}));
  $('add').reset();
  if (!r.ok) return status(typeof meta.detail === 'string' ? meta.detail : 'Could not add the song', { error: true });
  status(meta.status === 'ready' ? '' : 'Processing — a new song takes about five minutes; it opens by itself when ready');
  S.autoOpen = meta.id;
  refresh();
}

$('add').addEventListener('submit', e => {
  e.preventDefault();
  if ($('file').files[0]) addSong('file', $('file').files[0]);
  else if ($('url').value.trim()) addSong('url', $('url').value.trim());
});
$('file').onchange = () => { if ($('file').files[0]) addSong('file', $('file').files[0]); };

// drop an audio file anywhere on the page
const hasFile = e => [...(e.dataTransfer?.types ?? [])].includes('Files');
document.addEventListener('dragover', e => { if (hasFile(e)) { e.preventDefault(); document.body.classList.add('dropping'); } });
document.addEventListener('dragleave', e => { if (!e.relatedTarget) document.body.classList.remove('dropping'); });
document.addEventListener('drop', e => {
  if (!hasFile(e)) return;
  e.preventDefault();
  document.body.classList.remove('dropping');
  if (e.dataTransfer.files[0]) addSong('file', e.dataTransfer.files[0]);
});

async function loadSong(song) {
  stop();
  ctx.resume();
  status('Loading…');
  const slow = setTimeout(() => status('Updating this song to the latest analysis — about a minute, only this once…'), 3000);
  const r = await fetch(`/api/songs/${song.id}/analysis`).finally(() => clearTimeout(slow));
  if (!r.ok) return status('Could not open this song', { error: true });
  const an = await r.json();
  const midis = an.notes.map(n => n.midi);
  let saved = {}; // key, target octave and speed are remembered per song
  try { saved = JSON.parse(store(`song:${song.id}`, '{}')) || {}; } catch { /* start from defaults */ }
  Object.assign(S, {
    song, an, pos: 0, loop: null, pendingA: null, sel: null, undo: [], lines: lyricLines(an.words), lineIdx: -1, shownLine: undefined,
    activeWordIdx: -1, activeNote: null, onset: null,
    tune: an.tuning || 0, // semitones the recording sits off concert pitch; notes and your pitch are shown relative to it
    semis: clamp(saved.semis | 0, -12, 12), octave: clamp(saved.octave | 0, -2, 2),
    speed: [...$('speed').options].some(o => +o.value === saved.speed) ? saved.speed : 1,
    minMidi: midis.length ? Math.min(...midis) : 48, maxMidi: midis.length ? Math.max(...midis) : 72,
    sung: new Float32Array(Math.ceil(an.duration * SUNG_RATE) + 1).fill(NaN),
  });
  dropTake();
  STEMS.forEach(stem => { ch[stem].buffer = null; }); // never play the previous song under the new notes
  $('title').textContent = song.title;
  history.replaceState(null, '', `#${song.id}`);
  $('speed').value = String(S.speed);
  $('seek').max = an.duration;
  $('fixLyrics').hidden = false;
  syncLoopUi();
  if (store('ui:library', null) === null) setLibraryOpen(false, false);
  showKey();
  refresh();
  S.note = null;
  await loadStems();
  if (S.song === song && !$('status').textContent) lyricsNotice();
}

let stemTimer;
const reloadStemsSoon = () => { clearTimeout(stemTimer); stemTimer = setTimeout(loadStems, 400); };

async function loadStems() {
  const resume = S.playing;
  stop();
  const q = `?semitones=${S.semis}&speed=${S.speed}`;
  const key = S.loadKey = S.song.id + q;
  status(S.semis || S.speed !== 1 ? 'Rendering new key / speed…' : 'Loading stems…');
  try {
    const buffers = await Promise.all(STEMS.map(async stem => {
      const r = await fetch(`/api/songs/${S.song.id}/stems/${stem}${q}`);
      if (!r.ok) throw new Error(`${stem}: ${r.status}`);
      return ctx.decodeAudioData(await r.arrayBuffer());
    }));
    if (S.loadKey !== key) return; // a newer key/speed/song was requested meanwhile
    STEMS.forEach((stem, i) => { ch[stem].buffer = buffers[i]; });
    status(S.note ?? '');
    S.note = null;
    if (resume) play();
  } catch (err) {
    if (S.loadKey === key) status(`Could not load stems (${err.message})`, { error: true });
  }
}

// ---------- transport ----------
const shift = () => S.semis + 12 * S.octave; // semitones applied to target notes
const latency = () => (+$('latency').value || 0) / 1000;

function currentPos() {
  if (!S.playing) return S.pos;
  let p = S.p0 + Math.max(0, ctx.currentTime - S.t0) * S.speed;
  if (S.loop && !S.recording && p >= S.loop[1]) p = S.loop[0] + ((p - S.loop[0]) % (S.loop[1] - S.loop[0]));
  return p;
}

function play() {
  if (!S.an || !ch.lead.buffer || S.playing) return;
  ctx.resume();
  if (S.loop && (S.pos < S.loop[0] || S.pos >= S.loop[1])) S.pos = S.loop[0];
  if (S.pos >= S.an.duration - 0.05) S.pos = 0;
  const when = ctx.currentTime + 0.05;
  for (const name of [...STEMS, 'take']) {
    const c = ch[name];
    if (!c.buffer || (S.recording && name === 'take')) continue;
    const src = new AudioBufferSourceNode(ctx, { buffer: c.buffer });
    // Buffers are already rendered at S.speed, so song time t sits at t / speed in the buffer.
    if (S.loop && !S.recording) Object.assign(src, { loop: true, loopStart: S.loop[0] / S.speed, loopEnd: S.loop[1] / S.speed });
    src.connect(c.gain);
    src.start(when, S.pos / S.speed);
    S.sources.push(src);
  }
  Object.assign(S, { t0: when, p0: S.pos, playing: true });
  $('play').textContent = 'Pause';
}

function stop() {
  if (!S.playing) return;
  S.pos = Math.min(currentPos(), S.an.duration);
  S.playing = false;
  S.activeNote = null;
  S.onset = null;
  S.sources.forEach(s => s.stop());
  S.sources = [];
  guideEnv.gain.setTargetAtTime(0, ctx.currentTime, 0.015);
  $('play').textContent = 'Play';
  if (S.recording) S.recorder.stop();
}

function seek(t) {
  if (!S.an) return;
  const resume = S.playing && !S.recording;
  stop();
  S.activeNote = null;
  S.onset = null;
  S.pos = clamp(t, 0, S.an.duration);
  if (resume) play();
}

function syncLoopUi() {
  $('loopClear').disabled = !S.loop && S.pendingA == null;
}

function setLoop(loop) {
  S.loop = loop;
  S.pendingA = null;
  syncLoopUi();
  if (S.playing && !S.recording) seek(currentPos());
}

function chordAt(t) {
  const chords = S.an?.chords;
  if (!chords?.length) return null;
  let lo = 0, hi = chords.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (chords[mid].t > t) hi = mid - 1; else lo = mid + 1;
  }
  const c = chords[hi];
  return c && t < c.t + c.d ? c : null;
}

function noteAt(t) {
  const notes = S.an.notes;
  let lo = 0, hi = notes.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (notes[mid].t > t) hi = mid - 1; else lo = mid + 1;
  }
  const n = notes[hi];
  return n && t < n.t + n.d ? n : null;
}

function showKey() {
  $('key').textContent = (S.semis > 0 ? '+' : '') + S.semis;
  $('oct').textContent = (S.octave > 0 ? '+' : '') + S.octave;
  S.flats = useFlats(S.an?.key, S.semis);
  $('keyname').textContent = S.an?.key ? keyName(S.an.key, S.semis) : '';
  for (const [id, i] of [['lo', 0], ['hi', 1]]) $(id).value = noteName(S.range[i], S.flats);
}

function setKey(semis, octave) {
  if (!S.an) return;
  semis = clamp(semis, -12, 12);
  const changed = semis !== S.semis;
  Object.assign(S, { semis, octave: clamp(octave, -2, 2) });
  showKey();
  saveSong();
  if (changed) reloadStemsSoon();
}

const saveSong = () => save(`song:${S.song.id}`, JSON.stringify({ semis: S.semis, octave: S.octave, speed: S.speed }));

$('play').onclick = () => (S.playing ? stop() : play());
document.querySelectorAll('[data-key]').forEach(b => b.onclick = () => setKey(S.semis + +b.dataset.key, S.octave));
document.querySelectorAll('[data-oct]').forEach(b => b.onclick = () => setKey(S.semis, S.octave + +b.dataset.oct));
$('fit').onclick = () => {
  if (!S.an?.notes.length) return;
  const { shift, outside } = bestShift(S.an.notes, ...S.range);
  // an octave of the shift costs nothing (the notes just move); only the remainder re-keys the audio
  const semis = ((shift + 6) % 12 + 12) % 12 - 6;
  const rekey = semis !== S.semis;
  setKey(semis, (shift - semis) / 12);
  const total = S.an.notes.reduce((sum, n) => sum + n.d, 0);
  const range = `${noteName(S.range[0], S.flats)}–${noteName(S.range[1], S.flats)}`;
  S.note = outside > 0
    ? `Closest fit to ${range}: ${Math.round(100 * outside / total)}% of the singing is still outside it`
    : shift ? `Moved the melody ${shift > 0 ? 'up' : 'down'} ${Math.abs(shift)} semitones to fit ${range}` : `Already fits ${range}`;
  if (!rekey) { status(S.note); S.note = null; } // otherwise shown once the new key has loaded
};
window.addEventListener('hashchange', () => { if (location.hash.slice(1) !== S.song?.id) location.reload(); });
$('speed').onchange = e => {
  if (!S.an) return;
  S.speed = +e.target.value;
  saveSong();
  dropTake(); // a take is recorded against one tempo
  reloadStemsSoon();
};
$('seek').oninput = e => seek(+e.target.value);
$('seek').onchange = e => e.target.blur(); // hand the arrow keys and space back to the shortcuts

function loopLine() {
  const line = S.shownLine;
  if (!line) return status('No lyric line here to loop');
  setLoop([Math.max(0, line.t - 0.4), Math.min(S.an.duration, line.end + 0.4)]);
  seek(S.loop[0]);
}
$('loopLine').onclick = loopLine;
$('loopA').onclick = () => { if (S.an) { S.pendingA = currentPos(); syncLoopUi(); } };
$('loopB').onclick = () => {
  const b = currentPos();
  if (S.pendingA != null && b > S.pendingA + 0.2) setLoop([S.pendingA, b]);
  else status('Set A first, then B later in the song');
};
$('loopClear').onclick = () => setLoop(null);

document.addEventListener('keydown', ev => {
  const e = { code: ev.code, repeat: ev.repeat, metaKey: ev.metaKey, ctrlKey: ev.ctrlKey, altKey: ev.altKey, shiftKey: ev.shiftKey,
    target: ev.target instanceof Element ? ev.target : document.body, preventDefault: () => ev.preventDefault() };
  if ($('lyricsDialog').open) return;
  if (e.code === 'Escape' && !$('setupPopover').hidden && e.target !== wordBox) {
    e.preventDefault();
    setSetupOpen(false);
    return;
  }
  // shortcuts work wherever the focus is, except while typing or in modal dialogs
  if (e.target.matches('input:not([type=range]):not([type=file]), textarea, select')) return;
  if (e.code === 'Slash' && e.shiftKey && !e.metaKey && !e.ctrlKey && !e.altKey) {
    e.preventDefault();
    helpDlg.open ? helpDlg.close() : openHelp();
    return;
  }
  if (helpDlg.open) return;
  if ((e.metaKey || e.ctrlKey) && e.code === 'KeyZ' && S.edit) { e.preventDefault(); undo(); }
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.code === 'Escape') {
    if (S.an) setLoop(null);
    return;
  }
  if (e.code === 'Space') {
    e.preventDefault();
    if (e.target.matches('button, input')) e.target.blur(); // or the key-up would also press that button
    if (!e.repeat) S.playing ? stop() : play();
  }
  const slider = e.target.matches('input[type=range]'); // sliders use the arrow keys themselves
  if (e.code === 'ArrowLeft' && !slider) seek(currentPos() - 5);
  if (e.code === 'ArrowRight' && !slider) seek(currentPos() + 5);
  if (e.code === 'KeyB') setLibraryOpen($('libraryDrawer').classList.contains('collapsed'));
  if (e.code === 'KeyM') setMixerOpen($('mixerDrawer').classList.contains('collapsed'));
  if (e.code === 'KeyL' && S.an) loopLine();
  if (e.code === 'KeyE' && S.an) setEdit(!S.edit);
  if (S.edit && S.sel && !slider) {
    if (e.code === 'Delete' || e.code === 'Backspace') { e.preventDefault(); deleteNote(); }
    if ((e.code === 'ArrowUp' || e.code === 'ArrowDown') && 'midi' in S.sel) {
      e.preventDefault();
      pushUndo();
      S.sel.midi = clamp(S.sel.midi + (e.code === 'ArrowUp' ? 1 : -1), 0, 127);
      beep(S.sel.midi);
      afterEdit();
    }
  }
});

// ---------- range + latency settings ----------
for (const [id, i] of [['lo', 0], ['hi', 1]]) {
  $(id).value = noteName(S.range[i]);
  $(id).onchange = e => {
    const m = parseNote(e.target.value);
    const ok = m != null && (i ? m > S.range[0] : m < S.range[1]);
    e.target.setAttribute('aria-invalid', !ok);
    $('rangeError').hidden = ok;
    if (!ok) return status('Type a note name with its octave, like F2 or Bb3', { error: true });
    S.range[i] = m;
    e.target.value = noteName(m, S.flats);
    save(id, noteName(m));
  };
}
$('latency').value = store('latency', '60');
$('latency').onchange = e => save('latency', e.target.value);

// ---------- microphone, recording, A/B ----------
async function micOn() {
  if (S.mic) return true;
  try {
    // The browser's voice processing bends pitch and fights the music; we want the raw signal.
    S.mic = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
  } catch {
    status('Microphone access was blocked — allow it in the browser to see your pitch', { error: true });
    return false;
  }
  await ctx.resume();
  S.analyser = new AnalyserNode(ctx, { fftSize: 2048 });
  ctx.createMediaStreamSource(S.mic).connect(S.analyser);
  S.micBuf = new Float32Array(S.analyser.fftSize);
  $('mic').textContent = 'Mic on';
  $('mic').setAttribute('aria-pressed', true);
  return true;
}

function micOff() {
  S.mic.getTracks().forEach(t => t.stop());
  S.mic = S.analyser = null;
  S.cursorMidi = null;
  $('mic').textContent = 'Mic off';
  $('mic').setAttribute('aria-pressed', false);
  $('sung').textContent = '–';
  $('sung').dataset.state = 'idle';
}

$('mic').onclick = () => (S.mic ? (S.recording || micOff()) : micOn());

$('rec').onclick = async () => {
  if (S.recording) return stop();
  if (!S.an || !ch.lead.buffer || !(await micOn())) return;
  stop();
  const chunks = [];
  S.recorder = new MediaRecorder(S.mic);
  S.recorder.ondataavailable = e => chunks.push(e.data);
  S.recorder.onstop = () => finishTake(chunks);
  S.recording = true; // before play(): a recording pass plays straight through instead of looping
  play();
  S.recorder.start();
  S.recCtx = ctx.currentTime;
  $('rec').setAttribute('aria-pressed', true);
  $('rec').textContent = '■ Stop';
};

async function finishTake(chunks) {
  S.recording = false;
  $('rec').setAttribute('aria-pressed', false);
  $('rec').textContent = '● Record';
  try {
    const rec = await ctx.decodeAudioData(await new Blob(chunks).arrayBuffer());
    // Lay the take into a silent buffer as long as the stems so it plays, seeks and loops like one.
    const ref = ch.lead.buffer;
    const take = new AudioBuffer({ length: ref.length, sampleRate: ref.sampleRate, numberOfChannels: 1 });
    const start = Math.round((S.p0 / S.speed + (S.recCtx - S.t0) - latency()) * ref.sampleRate);
    const data = rec.getChannelData(0).subarray(Math.max(0, -start), Math.max(0, ref.length - start));
    if (data.length) take.getChannelData(0).set(data, Math.max(0, start));
    ch.take.buffer = take;
    ch.take.el.hidden = false;
    $('ab').disabled = false;
    status('Take recorded — press A/B while playing to compare with the original');
  } catch {
    status('Could not read the recording', { error: true });
  }
}

function dropTake() {
  ch.take.buffer = null;
  ch.take.el.hidden = true;
  if (!ch.take.mute) { ch.take.mute = true; ch.lead.mute = false; }
  $('ab').disabled = true;
  applyMix();
}

$('ab').onclick = () => {
  const toTake = ch.take.mute;
  ch.take.mute = !toTake;
  ch.lead.mute = toTake;
  applyMix();
};

// ---------- lyrics: look up online, or paste ----------
const dlg = $('lyricsDialog');
const pct = m => `${Math.round(100 * m)}%`;

function describeLyrics() {
  const l = S.an.lyrics ?? { source: 'heard' };
  $('lyricsNow').textContent = l.source === 'pasted' ? 'Now using the lyrics you provided.'
    : l.source === 'heard' ? 'No lyrics for this song were found online, so these are what speech recognition heard — expect mistakes. Search with the artist’s name, or paste the real lyrics below.'
    : `Now using the real lyrics from ${l.source}: “${l.title}” by ${l.artist}.`;
}

$('fixLyrics').onclick = () => {
  describeLyrics();
  $('lyricsQuery').value = S.song.title.replace(/[([{].*?[)\]}]/g, ' ').replace(/\s+/g, ' ').trim();
  $('lyricsResults').replaceChildren();
  // the lyrics in use, ready to correct; applying them again re-times them to the recording
  const known = (S.an.lyrics?.source ?? 'heard') !== 'heard';
  $('lyricsText').value = known ? S.an.words.map((w, i) => (i ? (w.nl ? '\n' : ' ') : '') + w.w).join('') : '';
  dlg.showModal();
};
$('lyricsClose').onclick = () => dlg.close();
dlg.addEventListener('click', e => { if (e.target === dlg) dlg.close(); });

$('lyricsSearch').addEventListener('submit', async e => {
  e.preventDefault();
  const q = $('lyricsQuery').value.trim();
  if (q.length < 2) return;
  const note = text => { const li = document.createElement('li'); li.className = 'hint'; li.textContent = text; $('lyricsResults').replaceChildren(li); };
  note('Searching…');
  const r = await fetch(`/api/lyrics?q=${encodeURIComponent(q)}`);
  if (!r.ok) return note('Could not reach the lyrics service. Check your connection, or paste the lyrics below.');
  const found = await r.json();
  if (!found.length) return note('Nothing found. Try “title artist”, or copy the lyrics from a lyrics site and paste them below.');
  $('lyricsResults').replaceChildren(...found.map(c => {
    const li = document.createElement('li'), b = document.createElement('button');
    b.textContent = `${c.title} — ${c.artist} (${fmt(c.duration)}, ${c.source})`;
    b.onclick = () => { $('lyricsText').value = c.text; $('lyricsApply').focus(); };
    li.append(b);
    return li;
  }));
});

async function applyLyrics(text) {
  $('lyricsNow').textContent = 'Timing the lyrics to the recording… (the first time takes longer)';
  const r = await fetch(`/api/songs/${S.song.id}/lyrics`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text }) });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) { $('lyricsNow').textContent = typeof body.detail === 'string' ? body.detail : 'Could not use these lyrics'; return; }
  Object.assign(S.an, body);
  Object.assign(S, { lines: lyricLines(S.an.words), lineIdx: -1, shownLine: undefined });
  dlg.close();
  const m = body.lyrics.match;
  status(body.lyrics.source === 'heard' ? 'Back to the automatic transcription'
    : m < 0.2 ? 'Lyrics set. Very little of it matches what is sung, so the timing may be off — check it is the right song and version'
    : 'Lyrics set and timed to the recording');
}
$('lyricsApply').onclick = () => { if ($('lyricsText').value.trim()) applyLyrics($('lyricsText').value); };
$('lyricsRevert').onclick = () => applyLyrics('');

// say so once per song when the lyrics on screen are only what was heard
function lyricsNotice() {
  if (S.an.words.length && (S.an.lyrics?.source ?? 'heard') === 'heard') status('Lyrics for this song were not found online; showing what was heard. Use “Fix lyrics” to paste the real ones.');
}

// ---------- piano roll ----------
const cv = $('roll');
const g = cv.getContext('2d');
const GUT = 48, TOP = 26, BOT = 32;
const playX = () => GUT + (cv.clientWidth - GUT) * 0.3;

// Where things sit on the roll for a given playhead position: time <-> x, pitch <-> y.
function geom(pos) {
  const W = cv.clientWidth, H = cv.clientHeight, px = playX(), sh = shift(), [rlo, rhi] = S.range;
  const pad = S.edit ? 5 : 2; // edit mode leaves room to drag notes past the current extremes
  const lo = Math.min(S.minMidi + sh, rlo) - pad, hi = Math.max(S.maxMidi + sh, rhi) + pad;
  const rh = (H - TOP - BOT) / (hi - lo + 1);
  return {
    W, H, px, sh, lo, hi, rh, rlo, rhi,
    X: t => px + (t - pos) * PPS, T: x => pos + (x - px) / PPS,
    Y: m => TOP + (hi - m) * rh, // top edge of a pitch row; fractional pitches land in between
    M: y => hi - Math.floor((y - TOP) / rh),
    tMin: pos - (px - GUT) / PPS, tMax: pos + (W - px) / PPS,
  };
}

function draw(pos, sungMidi, activeTarget) {
  const T = getTheme(S.theme);
  const reduced = reducedMotion();
  const dpr = devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.fillStyle = T.roll;
  g.fillRect(0, 0, W, H);
  g.textBaseline = 'middle';
  if (!S.an) {
    g.fillStyle = T.dim;
    g.font = `400 12.5px ${T.mono}`;
    g.textAlign = 'center';
    g.fillText(S.song ? 'LOADING TRACK…' : 'OPEN LIBRARY (B) OR DROP AN AUDIO FILE TO BEGIN', W / 2, H / 2);
    g.textAlign = 'left';
    return;
  }

  const { px, sh, lo, hi, rh, rlo, rhi, X, Y, tMin, tMax } = geom(pos);
  const isBlack = m => [1, 3, 6, 8, 10].includes(((m % 12) + 12) % 12);

  // pitch rows: whisper-subtle alternating bands
  for (let m = lo; m <= hi; m++) {
    g.fillStyle = isBlack(m) ? T.rowAlt : T.roll;
    g.fillRect(GUT, Y(m), W - GUT, rh + 0.5);
    if (((m % 12) + 12) % 12 === 0) {
      g.fillStyle = T.line;
      g.fillRect(GUT, Y(m) + rh, W - GUT, 1);
    }
  }

  // comfortable vocal range band + dashed hairline bounds
  const bandTop = Math.max(TOP, Y(rhi)), bandBot = Math.min(H - BOT, Y(rlo) + rh);
  if (bandBot > bandTop) {
    g.save();
    g.globalAlpha = 0.055;
    g.fillStyle = T.noteStroke;
    g.fillRect(GUT, bandTop, W - GUT, bandBot - bandTop);
    g.globalAlpha = 0.5;
    g.strokeStyle = T.noteStroke;
    g.lineWidth = 1;
    g.setLineDash([2, 4]);
    g.beginPath();
    g.moveTo(GUT, Y(rhi) + 0.5); g.lineTo(W, Y(rhi) + 0.5);
    g.moveTo(GUT, Y(rlo) + rh + 0.5); g.lineTo(W, Y(rlo) + rh + 0.5);
    g.stroke();
    g.restore();
  }

  // subtle vertical chord-change hairline guides across roll
  g.fillStyle = T.lineSoft;
  for (const c of S.an.chords) {
    if (c.t < tMin || c.t > tMax) continue;
    g.fillRect(Math.round(X(c.t)) + 0.5, TOP, 1, H - TOP - BOT);
  }

  // loop region
  if (S.loop) {
    g.fillStyle = T.loopTint;
    g.fillRect(X(S.loop[0]), TOP, (S.loop[1] - S.loop[0]) * PPS, H - TOP - BOT);
  }
  for (const t of S.loop ?? (S.pendingA != null ? [S.pendingA] : [])) {
    g.fillStyle = T.loopEdge;
    g.fillRect(X(t), TOP, 1, H - TOP - BOT);
  }

  // target notes with playhead sweep fill & out-of-range dashed outline
  const activeBlocks = new Path2D(), shown = [];
  const notePad = rh > 8 ? 1.5 : 0.5;
  const noteH = Math.max(3, rh - 2 * notePad);
  for (const n of S.an.notes) {
    if (n.t + n.d < tMin || n.t > tMax) continue;
    const m = n.midi + sh, x = X(n.t), w = Math.max(2, n.d * PPS - 1), y = Y(m) + notePad;
    const inRange = m >= rlo && m <= rhi;
    const frac = noteSweepFraction(pos, n);
    if (!inRange) {
      g.save();
      g.globalAlpha = frac > 0 && frac < 1 ? 0.24 : 0.14;
      g.fillStyle = T.oob;
      g.fillRect(x, y, w, noteH);
      g.globalAlpha = 0.9;
      g.strokeStyle = T.oob;
      g.lineWidth = 1;
      g.setLineDash([3, 2]);
      g.strokeRect(x + 0.5, y + 0.5, Math.max(1, w - 1), Math.max(1, noteH - 1));
      g.restore();
    } else if (T.fadePast && frac >= 1) {
      g.fillStyle = T.notePast;
      g.fillRect(x, y, w, noteH);
    } else if (frac > 0 && frac < 1) {
      g.fillStyle = T.noteFill;
      g.fillRect(x, y, w, noteH);
      const sw = Math.max(1, w * frac);
      g.fillStyle = T.noteActive;
      g.fillRect(x, y, sw, noteH);
      activeBlocks.rect(x, y, sw, noteH);
      g.strokeStyle = T.noteStroke;
      g.lineWidth = 0.8;
      g.strokeRect(x + 0.5, y + 0.5, Math.max(1, w - 1), Math.max(1, noteH - 1));
    } else {
      g.fillStyle = T.noteFill;
      g.fillRect(x, y, w, noteH);
      g.strokeStyle = T.noteStroke;
      g.lineWidth = 0.8;
      g.strokeRect(x + 0.5, y + 0.5, Math.max(1, w - 1), Math.max(1, noteH - 1));
    }
    shown.push([n, m, x, w]);
    if (n === S.sel) {
      g.strokeStyle = T.ink;
      g.lineWidth = 1.5;
      g.strokeRect(x - 1, Y(m) + 0.5, w + 2, rh - 1);
    }
  }

  // original singer's pitch trace: muted on roll, contrast-inverted inside swept active blocks
  const curve = new Path2D();
  let pen = false;
  for (let i = Math.max(0, Math.floor(tMin / S.an.hop)); i < Math.min(S.an.f0.length, tMax / S.an.hop); i++) {
    const v = S.an.f0[i];
    if (v == null) { pen = false; continue; }
    const x = X(i * S.an.hop), y = Y(v + sh - 0.5);
    pen ? curve.lineTo(x, y) : curve.moveTo(x, y);
    pen = true;
  }
  g.save();
  g.lineWidth = 1.3;
  g.lineJoin = 'round';
  g.globalAlpha = 0.55;
  g.strokeStyle = T.f0;
  g.stroke(curve);
  g.clip(activeBlocks);
  g.globalAlpha = 0.9;
  g.strokeStyle = T.f0OnNote;
  g.stroke(curve);
  g.restore();

  // scientific pitch names above wide notes
  g.font = `400 ${clamp(rh - 2, 9, 11)}px ${T.mono}`;
  g.fillStyle = T.dim;
  for (const [, m, x, w] of shown) {
    if (w <= 16) continue;
    g.fillText(noteName(m, S.flats), x, Y(m) - 5);
  }

  // historical sung pitch trail: target-relative cobalt/vermilion, neutral dim when idle
  const dotW = PPS / SUNG_RATE + 0.5;
  for (let i = Math.max(0, Math.floor(tMin * SUNG_RATE)); i < Math.min(S.sung.length, tMax * SUNG_RATE); i++) {
    const v = S.sung[i];
    if (Number.isNaN(v)) continue;
    const target = noteAt(i / SUNG_RATE);
    const st = pitchState(v, target ? target.midi + sh : null);
    g.fillStyle = st === 'ok' ? T.pitchOk : st === 'off' ? T.pitchOff : T.dim;
    g.globalAlpha = st === 'idle' ? 0.55 : 0.92;
    g.fillRect(X(i / SUNG_RATE), Y(v - 0.5) - 1.25, dotW, 2.5);
  }
  g.globalAlpha = 1;

  // top chord strip and bottom lyric strip
  g.fillStyle = T.panel;
  g.fillRect(0, 0, W, TOP);
  g.fillRect(0, H - BOT, W, BOT);
  g.fillStyle = T.line;
  g.fillRect(0, TOP - 1, W, 1);
  g.fillRect(0, H - BOT, W, 1);

  g.font = `400 11px ${T.mono}`;
  for (const c of S.an.chords) {
    if (c.t + c.d < tMin || c.t > tMax) continue;
    g.fillStyle = T.line;
    g.fillRect(X(c.t), 5, 1, TOP - 10);
    g.fillStyle = pos >= c.t && pos < c.t + c.d ? T.noteActive : T.dim;
    g.fillText(transposeChord(c.label, S.semis, S.flats), X(c.t) + 6, TOP / 2);
  }
  let lastEnd = -Infinity;
  S.wordRects = []; // where each word was drawn, for dragging it in edit mode
  for (const w of S.an.words) {
    if (w.t < tMin - 3 || w.t > tMax) continue;
    const now = pos >= w.t && pos < w.t + w.d;
    g.font = `400 12.5px ${T.mono}`;
    const x = Math.max(X(w.t), lastEnd + 7); // nudge right rather than overprint in fast passages
    g.fillStyle = now ? T.pitchOk : S.sel === w ? T.ink : T.dim;
    g.fillText(w.w, x, H - BOT / 2 + 1);
    lastEnd = x + g.measureText(w.w).width;
    S.wordRects.push({ w, x, width: lastEnd - x });
    if (S.edit) { // a slim bar for how long the word lasts: its left end is the start time, the right end can be dragged
      const bx = X(w.t), bw = Math.max(3, w.d * PPS - 2);
      g.globalAlpha = now || S.sel === w ? 1 : 0.6;
      g.fillStyle = S.sel === w ? T.ink : now ? T.pitchOk : T.noteStroke;
      g.fillRect(bx, H - BOT + 3, bw, 3);
      g.globalAlpha = 1;
      S.wordRects.at(-1).bar = [bx, bx + bw];
    }
  }

  // piano-key gutter (left 48px)
  g.fillStyle = T.panel;
  g.fillRect(0, 0, GUT, H);
  for (let m = lo; m <= hi; m++) {
    if (!isBlack(m)) continue;
    const ky = Y(m) + 1, kh = Math.max(2, rh - 2);
    if (ky + kh < TOP || ky > H - BOT) continue;
    g.fillStyle = S.theme === 'dark' ? T.line : T.ink;
    g.globalAlpha = S.theme === 'dark' ? 0.95 : 0.72;
    g.fillRect(0, ky, 13, kh);
  }
  g.globalAlpha = 1;
  g.fillStyle = T.line;
  g.fillRect(GUT - 1, 0, 1, H);

  g.font = `400 ${clamp(rh - 1, 9, 10.5)}px ${T.mono}`;
  g.textAlign = 'right';
  for (let m = lo; m <= hi; m++) {
    const isC = ((m % 12) + 12) % 12 === 0;
    if (isBlack(m) || (rh < 10 && !isC && m !== rlo && m !== rhi)) continue;
    g.fillStyle = m === rlo || m === rhi ? T.noteStroke : isC ? T.ink : T.dim;
    g.fillText(noteName(m, S.flats), GUT - 5, Y(m) + rh / 2 + 0.5);
  }
  g.textAlign = 'left';

  // onset glint ring when playhead strikes a new note
  const glint = glintState(performance.now(), S.onset?.t ?? null, reduced);
  if (glint && S.onset) {
    g.save();
    g.strokeStyle = T.noteActive;
    g.globalAlpha = glint.alpha;
    g.lineWidth = 1;
    g.beginPath();
    g.arc(px, clamp(Y(S.onset.midi + sh - 0.5), TOP, H - BOT), glint.r, 0, 2 * Math.PI);
    g.stroke();
    g.restore();
  }

  // crisp 1px playhead + triangle cap
  g.fillStyle = T.playhead;
  g.fillRect(Math.round(px) + 0.5, TOP, 1, H - TOP - BOT);
  g.beginPath();
  g.moveTo(px - 3.5, TOP);
  g.lineTo(px + 4.5, TOP);
  g.lineTo(px + 0.5, TOP + 5);
  g.closePath();
  g.fill();

  // smoothed live pitch cursor + quiet cobalt/ice lock-in ring
  if (sungMidi != null) {
    S.cursorMidi = reduced || S.cursorMidi == null ? sungMidi : S.cursorMidi + (sungMidi - S.cursorMidi) * 0.35;
    const cy = clamp(Y(S.cursorMidi - 0.5), TOP, H - BOT);
    const st = pitchState(sungMidi, liveTargetMidi(activeTarget, S.playing, sh));
    const col = st === 'ok' ? T.pitchOk : st === 'off' ? T.pitchOff : T.ink;
    if (st === 'ok') {
      g.save();
      g.strokeStyle = T.pitchOk;
      g.globalAlpha = 0.35;
      g.lineWidth = 1.2;
      g.beginPath();
      g.arc(px + 0.5, cy, 8, 0, 2 * Math.PI);
      g.stroke();
      g.restore();
    }
    g.fillStyle = col;
    g.strokeStyle = T.roll;
    g.lineWidth = 1.5;
    g.beginPath();
    g.arc(px + 0.5, cy, 3.8, 0, 2 * Math.PI);
    g.fill();
    g.stroke();
  } else {
    S.cursorMidi = null;
  }
}

// ---------- scrolling and zooming the roll ----------
cv.addEventListener('wheel', e => {
  if (!S.an) return;
  if (e.ctrlKey) { // trackpad pinch (or ctrl + wheel): zoom the time axis
    e.preventDefault();
    PPS = clamp(PPS * Math.exp(-e.deltaY * 0.01), 30, 600);
    return;
  }
  const main = document.querySelector('main');
  const sideways = Math.abs(e.deltaX) > Math.abs(e.deltaY);
  // a vertical swipe scrolls the page when the page has somewhere to go, otherwise it scrolls the song too
  if (!sideways && !e.shiftKey && main.scrollHeight > main.clientHeight + 1) return;
  e.preventDefault();
  if (S.recording) return;
  if (S.playing) { stop(); S.scrubResume = true; } // audio pauses while you scroll and picks up where you stop
  S.pos = clamp(S.pos + (sideways ? e.deltaX : e.deltaY) / PPS, 0, S.an.duration);
  clearTimeout(S.scrubTimer);
  S.scrubTimer = setTimeout(() => { if (S.scrubResume) { S.scrubResume = false; play(); } }, 250);
}, { passive: false });

// ---------- edit mode: correct notes and lyric timing by hand ----------
function setEdit(on) {
  S.edit = on;
  S.sel = null;
  $('edit').setAttribute('aria-pressed', on);
  $('editBar').hidden = !on;
  cv.style.cursor = on ? 'default' : '';
}
$('edit').onclick = () => { if (S.an) setEdit(!S.edit); };

function pushUndo() {
  S.an.auto_notes ??= structuredClone(S.an.notes); // the server keeps the same copy for "Reset notes"
  S.undo.push(JSON.stringify({ notes: S.an.notes, words: S.an.words }));
  if (S.undo.length > 100) S.undo.shift();
}

function undo() {
  const last = S.undo.pop();
  if (!last) return status('Nothing to undo');
  Object.assign(S.an, JSON.parse(last));
  S.sel = null;
  afterEdit();
}
$('undo').onclick = undo;

function afterEdit() {
  const an = S.an, id = S.song.id, r3 = v => Math.round(v * 1000) / 1000;
  for (const x of [...an.notes, ...an.words]) { x.t = r3(x.t); x.d = r3(x.d); }
  const midis = an.notes.map(n => n.midi);
  Object.assign(S, {
    minMidi: midis.length ? Math.min(...midis) : 48, maxMidi: midis.length ? Math.max(...midis) : 72,
    lines: lyricLines(an.words), lineIdx: -1, shownLine: undefined,
  });
  clearTimeout(S.saveTimer);
  S.saveTimer = setTimeout(async () => {
    const r = await fetch(`/api/songs/${id}/edits`, {
      method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ notes: an.notes, words: an.words }),
    }).catch(() => null);
    status(r?.ok ? '' : 'Could not save your edits — is the app still running?', { error: !r?.ok });
  }, 500);
}

function deleteNote() {
  if (!S.sel) return status('Click a note or a lyric word first to select it');
  pushUndo();
  if ('midi' in S.sel) S.an.notes = S.an.notes.filter(n => n !== S.sel);
  else { // a lyric word: the word after it takes over a line start
    const words = S.an.words, i = words.indexOf(S.sel);
    if (S.sel.nl && words[i + 1]) words[i + 1].nl = true;
    words.splice(i, 1);
  }
  S.sel = null;
  afterEdit();
}
$('delNote').onclick = deleteNote;

$('resetNotes').onclick = () => {
  if (!S.an.auto_notes) return status('The notes are already the automatic ones');
  if (!confirm('Throw away your note corrections and go back to the automatic notes? (Undo brings them back.)')) return;
  pushUndo();
  S.an.notes = structuredClone(S.an.auto_notes);
  S.sel = null;
  afterEdit();
};

// a short tone, so you hear the pitch of the note you are editing
function beep(midi) {
  ctx.resume();
  const osc = new OscillatorNode(ctx, { type: 'triangle', frequency: midiToHz(midi + shift() + S.tune) });
  const env = new GainNode(ctx, { gain: 0.2 });
  osc.connect(env).connect(ctx.destination);
  env.gain.setTargetAtTime(0, ctx.currentTime + 0.15, 0.04);
  osc.start();
  osc.stop(ctx.currentTime + 0.4);
}

const EDGE = 6; // px from a note's end that grabs the end instead of the whole note
function hit(e, G) {
  const x = e.offsetX, y = e.offsetY;
  if (y >= G.H - BOT) {
    const rects = S.wordRects ?? [];
    if (y < G.H - BOT + 11) { // on the duration bars: the right end changes the length, the rest moves the word
      const end = rects.findLast(r => r.bar && Math.abs(x - r.bar[1]) <= EDGE && x > r.bar[0] + 1);
      if (end) return { kind: 'wordEnd', w: end.w };
      const bar = rects.findLast(r => r.bar && x >= r.bar[0] - 2 && x <= r.bar[1]);
      if (bar) return { kind: 'word', w: bar.w };
    }
    const r = rects.findLast(r => x >= r.x - 3 && x <= r.x + r.width + 3);
    return r ? { kind: 'word', w: r.w } : { kind: 'none' };
  }
  if (y < TOP || x < GUT) return { kind: 'none' };
  const midi = G.M(y) - G.sh;
  const n = S.an.notes.find(n => n.midi === midi && x >= G.X(n.t) - 2 && x <= G.X(n.t + n.d) + 2);
  if (!n) return { kind: 'draw', t: G.T(x), midi };
  const wide = n.d * PPS > 3 * EDGE;
  return { kind: wide && x - G.X(n.t) < EDGE ? 'left' : wide && G.X(n.t + n.d) - x < EDGE ? 'right' : 'move', n };
}

let drag = null;
const rollTime = e => currentPos() + (e.offsetX - playX()) / PPS;
cv.addEventListener('pointerdown', e => {
  if (!S.an || e.button) return;
  try { cv.setPointerCapture(e.pointerId); } catch { /* not a live pointer: the drag still works inside the roll */ }
  const h = S.edit && !e.shiftKey ? hit(e, geom(currentPos())) : { kind: 'none' };
  drag = { ...h, x0: e.offsetX, y0: e.offsetY, t0: rollTime(e), moved: false, whole: e.altKey };
});

cv.addEventListener('pointermove', e => {
  if (!S.an) return;
  if (!drag) { // show what a drag would grab
    if (S.edit) cv.style.cursor = { left: 'ew-resize', right: 'ew-resize', move: 'grab', word: 'grab', wordEnd: 'ew-resize', draw: 'crosshair' }[hit(e, geom(currentPos())).kind] ?? 'default';
    return;
  }
  if (drag.kind === 'none') return;
  const dx = e.offsetX - drag.x0, dy = e.offsetY - drag.y0, dur = S.an.duration;
  if (!drag.moved) {
    if (Math.hypot(dx, dy) < 4) return;
    drag.moved = true;
    if (S.playing) stop(); // the roll must hold still while something is dragged
    pushUndo();
    if (drag.kind === 'draw') {
      drag.n = { t: drag.t, d: 0.05, midi: drag.midi };
      S.an.notes.push(drag.n);
      beep(drag.midi);
    }
    if (drag.n) { S.sel = drag.n; drag.o = { ...drag.n }; }
    if (drag.w) S.sel = drag.w;
    if (drag.kind === 'wordEnd') {
      const next = S.an.words[S.an.words.indexOf(drag.w) + 1];
      drag.o = { d: drag.w.d, max: Math.max(drag.w.d, (next ? next.t : dur) - drag.w.t) }; // up to where the next word starts
    }
    if (drag.kind === 'word') {
      const words = S.an.words, line = S.lines.find(l => l.words.includes(drag.w));
      drag.group = drag.whole ? line.words : [drag.w]; // Option/Alt-drag moves the whole line
      drag.o = drag.group.map(w => w.t);
      const i0 = words.indexOf(drag.group[0]), i1 = words.indexOf(drag.group.at(-1));
      drag.min = (i0 ? words[i0 - 1].t + 0.02 : 0) - drag.o[0]; // words keep their order
      drag.max = (words[i1 + 1] ? words[i1 + 1].t - 0.02 : dur) - drag.o.at(-1);
    }
  }
  const dt = dx / PPS, n = drag.n, o = drag.o;
  if (drag.kind === 'move') {
    n.t = clamp(o.t + dt, 0, dur - o.d);
    const midi = clamp(o.midi + Math.round(-dy / geom(S.pos).rh), 0, 127);
    if (midi !== n.midi) { n.midi = midi; beep(midi); }
  } else if (drag.kind === 'left') {
    n.t = clamp(o.t + dt, 0, o.t + o.d - 0.05);
    n.d = o.t + o.d - n.t;
  } else if (drag.kind === 'right') {
    n.d = clamp(o.d + dt, 0.05, dur - o.t);
  } else if (drag.kind === 'draw') {
    const end = clamp(drag.t + dt, 0, dur);
    n.t = Math.min(drag.t, end);
    n.d = Math.max(0.05, Math.abs(end - drag.t));
  } else if (drag.kind === 'word') {
    const s = clamp(dt, Math.min(drag.min, 0), Math.max(drag.max, 0));
    drag.group.forEach((w, i) => { w.t = o[i] + s; });
  } else if (drag.kind === 'wordEnd') {
    drag.w.d = clamp(o.d + dt, 0.05, o.max);
  }
});

cv.addEventListener('pointerup', e => {
  const d = drag;
  drag = null;
  if (!d) return;
  if (d.moved) { // an edit was dragged
    if (d.n) S.an.notes = fitNote(S.an.notes, d.n);
    return afterEdit();
  }
  const a = d.t0, b = rollTime(e);
  if (e.shiftKey && Math.abs(b - a) > 0.2) setLoop([clamp(Math.min(a, b), 0, S.an.duration), clamp(Math.max(a, b), 0, S.an.duration)]);
  else if (d.n) { S.sel = d.n; beep(d.n.midi); } // a click on a note selects it
  else if (d.w) S.sel = d.w; // and so does a click on a lyric word
  else if (!d.kind.startsWith('word') && !(S.edit && d.y0 >= cv.clientHeight - BOT)) { S.sel = null; seek(a); } // the lyric strip stays put for a double-click
});

// double-click in the lyric strip: type new words into the gap, or retype the word under the pointer
const wordBox = Object.assign(document.createElement('input'), { id: 'wordBox', hidden: true, autocomplete: 'off', spellcheck: false });
wordBox.setAttribute('aria-label', 'Lyric word');
document.body.append(wordBox);
let boxTarget = null; // { w } to retype a word, { t } to add words at a time
cv.addEventListener('dblclick', e => {
  if (!S.an || !S.edit || e.offsetY < cv.clientHeight - BOT) return;
  const G = geom(currentPos()), h = hit(e, G);
  if (S.playing) stop();
  boxTarget = h.w ? { w: h.w } : { t: G.T(e.offsetX) };
  wordBox.value = h.w?.w ?? '';
  wordBox.placeholder = h.w ? '' : 'new word(s)';
  const box = cv.getBoundingClientRect();
  Object.assign(wordBox.style, { left: `${clamp(e.clientX - 10, box.left, box.right - 150)}px`, top: `${box.bottom - BOT + 2}px` });
  wordBox.hidden = false;
  wordBox.focus();
  wordBox.select();
});

function closeWordBox(apply) {
  const target = boxTarget, typed = wordBox.value.trim().split(/\s+/).filter(Boolean);
  boxTarget = null;
  wordBox.hidden = true;
  if (!target || !apply || !typed.length || (typed.length === 1 && typed[0] === target.w?.w)) return;
  const words = S.an.words, old = target.w;
  let i, start, room;
  if (old) { // the typed words share the old word's time
    [i, start, room] = [words.indexOf(old), old.t, old.d];
  } else { // new words go between their neighbours, about 0.3 s each when there is room
    i = words.findIndex(w => w.t > target.t);
    if (i < 0) i = words.length;
    start = Math.max(target.t, i ? words[i - 1].t + 0.02 : 0);
    room = Math.min((words[i] ? words[i].t - 0.02 : S.an.duration) - start, 0.3 * typed.length);
    if (room < 0.02 * typed.length) return status('No room for a word here — move its neighbours apart first');
  }
  pushUndo();
  const step = room / typed.length;
  const added = typed.map((w, k) => ({ t: start + k * step, d: Math.max(0.05, step * (old ? 1 : 0.9)), w, ...(k === 0 && (old ? old.nl : i === 0) ? { nl: true } : {}) }));
  words.splice(i, old ? 1 : 0, ...added);
  S.sel = added[0];
  afterEdit();
}
wordBox.addEventListener('keydown', e => {
  if (e.code === 'Enter') closeWordBox(true);
  if (e.code === 'Escape') closeWordBox(false);
});
wordBox.addEventListener('blur', () => closeWordBox(true));
cv.addEventListener('pointercancel', () => { drag = null; });

// The line being sung, large above the roll, with the next one underneath.
function updateWordUnderline(activeSpan) {
  const bar = $('wordUnderline');
  if (!activeSpan) {
    bar.style.opacity = '0';
    return;
  }
  bar.style.top = '0px';
  bar.style.bottom = 'auto';
  bar.style.width = `${activeSpan.offsetWidth}px`;
  bar.style.transform = `translate(${activeSpan.offsetLeft}px, ${activeSpan.offsetTop + activeSpan.offsetHeight + 1}px)`;
  bar.style.opacity = '1';
}

function showLyrics(pos) {
  const lines = S.lines;
  let i = S.lineIdx;
  if (i >= lines.length || (i >= 0 && lines[i].t > pos + 0.5)) i = -1; // jumped backwards
  while (i + 1 < lines.length && lines[i + 1].t <= pos + 0.5) i++;
  S.lineIdx = i;
  // between lines, show the one coming up as soon as the last one has been over for a moment
  const show = i < 0 || (pos > lines[i].end + 1.5 && i + 1 < lines.length) ? i + 1 : i;
  const line = lines[show] ?? null;
  if (line !== S.shownLine) {
    S.shownLine = line;
    S.activeWordIdx = -1;
    $('line').replaceChildren(...(line?.words ?? []).flatMap(w => {
      const span = document.createElement('span');
      span.textContent = w.w;
      return [span, ' '];
    }));
    $('nextLine').textContent = lines[show + 1]?.words.map(w => w.w).join(' ') ?? '';
    if (!lines.length) $('nextLine').textContent = 'No lyrics were found for this song';
    updateWordUnderline(null);
    if (!reducedMotion()) {
      for (const el of [$('line'), $('nextLine')]) {
        el.classList.remove('line-enter');
        void el.offsetWidth;
        el.classList.add('line-enter');
      }
    }
  }
  let nowIdx = -1;
  line?.words.forEach((w, k) => {
    const span = $('line').children[k];
    const isNow = pos >= w.t && pos < w.t + w.d;
    span.classList.toggle('sung', pos >= w.t + w.d);
    span.classList.toggle('now', isNow);
    if (isNow) nowIdx = k;
  });
  if (nowIdx !== S.activeWordIdx) {
    S.activeWordIdx = nowIdx;
    updateWordUnderline(nowIdx >= 0 ? $('line').children[nowIdx] : null);
  }
}
window.addEventListener('resize', () => {
  updateWordUnderline(S.activeWordIdx >= 0 ? $('line').children[S.activeWordIdx] : null);
});

function frame() {
  requestAnimationFrame(frame);
  const pos = currentPos();
  if (S.playing && (pos >= S.an.duration || (S.recording && S.loop && pos >= S.loop[1]))) stop();

  const activeTarget = S.an && S.playing ? noteAt(pos) : null;
  let sungMidi = null;
  if (S.analyser) {
    S.analyser.getFloatTimeDomainData(S.micBuf);
    const hz = detectPitch(S.micBuf, ctx.sampleRate);
    if (hz) {
      sungMidi = hzToMidi(hz) - (S.tune || 0);
      const nearest = Math.round(sungMidi), cents = Math.round((sungMidi - nearest) * 100);
      $('sung').textContent = `${noteName(nearest, S.flats)} ${cents >= 0 ? '+' : ''}${cents}¢`;
      $('sung').dataset.state = pitchState(sungMidi, liveTargetMidi(activeTarget, S.playing, shift()));
      const t = pos - latency() * S.speed; // you sang this against what you heard a moment ago
      if (S.playing && t >= 0) S.sung[Math.floor(t * SUNG_RATE)] = sungMidi;
    } else {
      $('sung').textContent = '–';
      $('sung').dataset.state = 'idle';
    }
  }

  if (S.an) {
    const n = activeTarget;
    if (n && n !== S.activeNote) S.onset = { t: performance.now(), midi: n.midi };
    S.activeNote = n;
    if (n) guideOsc.frequency.setValueAtTime(midiToHz(n.midi + shift() + S.tune), ctx.currentTime);
    if (n && n !== S.guideNote) guideEnv.gain.setValueAtTime(0.05, ctx.currentTime); // re-strike, so repeated notes are heard as separate
    S.guideNote = n;
    guideEnv.gain.setTargetAtTime(n ? 0.3 : 0, ctx.currentTime, 0.015);
    $('time').textContent = `${fmt(pos)} / ${fmt(S.an.duration)}`;
    const activeChord = chordAt(pos);
    $('chordNow').textContent = activeChord ? transposeChord(activeChord.label, S.semis, S.flats) : '';
    if (document.activeElement !== $('seek')) $('seek').value = pos;
    showLyrics(pos);
  }
  draw(pos, sungMidi, activeTarget);
}

applyMix();
refresh();
frame();
