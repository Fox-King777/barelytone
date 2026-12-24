import { bestShift, detectPitch, hzToMidi, keyName, lyricLines, midiToHz, noteName, parseNote, transposeChord, useFlats } from './pitch.js';

const $ = id => document.getElementById(id);
const STEMS = ['lead', 'backing', 'drums', 'bass', 'other'];
const LABELS = { lead: 'Lead vocal', backing: 'Backing vocals', drums: 'Drums', bass: 'Bass', other: 'Instruments', guide: 'Guide melody', take: 'My take' };
const SUNG_RATE = 40; // sung-pitch samples kept per second of song
const PPS = 110; // piano roll pixels per second
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const fmt = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
const store = (k, fallback) => { try { return localStorage.getItem(k) ?? fallback; } catch { return fallback; } };
const save = (k, v) => { try { localStorage.setItem(k, v); } catch { /* private mode: settings just don't persist */ } };

const ctx = new AudioContext();
const S = {
  song: null, an: null, semis: 0, octave: 0, speed: 1,
  pos: 0, playing: false, t0: 0, p0: 0, sources: [],
  loop: null, pendingA: null, recording: false, sung: null,
  range: [parseNote(store('lo', 'F2')) ?? 41, parseNote(store('hi', 'D4')) ?? 62],
};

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

const status = msg => { $('status').textContent = msg; };

async function addSong(field, value) {
  const body = new FormData();
  body.append(field, value);
  status('Adding…');
  const r = await fetch('/api/songs', { method: 'POST', body });
  const meta = await r.json().catch(() => ({}));
  $('add').reset();
  if (!r.ok) return status(typeof meta.detail === 'string' ? meta.detail : 'Could not add the song');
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
  if (!r.ok) return status('Could not open this song');
  const an = await r.json();
  const midis = an.notes.map(n => n.midi);
  let saved = {}; // key, target octave and speed are remembered per song
  try { saved = JSON.parse(store(`song:${song.id}`, '{}')) || {}; } catch { /* start from defaults */ }
  Object.assign(S, {
    song, an, pos: 0, loop: null, pendingA: null, lines: lyricLines(an.words), lineIdx: -1, shownLine: undefined,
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
    if (S.loadKey === key) status(`Could not load stems (${err.message})`);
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
  S.pos = clamp(t, 0, S.an.duration);
  if (resume) play();
}

function setLoop(loop) {
  S.loop = loop;
  S.pendingA = null;
  if (S.playing && !S.recording) seek(currentPos());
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
$('loopA').onclick = () => { if (S.an) S.pendingA = currentPos(); };
$('loopB').onclick = () => {
  const b = currentPos();
  if (S.pendingA != null && b > S.pendingA + 0.2) setLoop([S.pendingA, b]);
  else status('Set A first, then B later in the song');
};
$('loopClear').onclick = () => setLoop(null);

document.addEventListener('keydown', e => {
  if (/INPUT|SELECT|BUTTON|TEXTAREA/.test(e.target.tagName) || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.code === 'Space') { e.preventDefault(); S.playing ? stop() : play(); }
  if (e.code === 'ArrowLeft') seek(currentPos() - 5);
  if (e.code === 'ArrowRight') seek(currentPos() + 5);
  if (e.code === 'KeyL' && S.an) loopLine();
  if (e.code === 'Escape' && S.an) setLoop(null);
});

// ---------- range + latency settings ----------
for (const [id, i] of [['lo', 0], ['hi', 1]]) {
  $(id).value = noteName(S.range[i]);
  $(id).onchange = e => {
    const m = parseNote(e.target.value);
    const ok = m != null && (i ? m > S.range[0] : m < S.range[1]);
    e.target.setAttribute('aria-invalid', !ok);
    if (!ok) return status('Type a note name with its octave, like F2 or Bb3');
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
    status('Microphone access was blocked — allow it in the browser to see your pitch');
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
  $('mic').textContent = 'Mic off';
  $('mic').setAttribute('aria-pressed', false);
  $('sung').textContent = '–';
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
    status('Could not read the recording');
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
  $('lyricsText').value = '';
  dlg.showModal();
};
$('lyricsClose').onclick = () => dlg.close();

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
const GUT = 46, TOP = 26, BOT = 32;
const playX = () => GUT + (cv.clientWidth - GUT) * 0.3;


function draw(pos, sungMidi) {
  const dpr = devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.fillStyle = '#12141a';
  g.fillRect(0, 0, W, H);
  g.textBaseline = 'middle';
  if (!S.an) {
    g.fillStyle = '#9aa1b2';
    g.font = '16px system-ui';
    g.textAlign = 'center';
    g.fillText(S.song ? 'Loading…' : 'Pick a song on the left, or drop an audio file anywhere to add one', W / 2, H / 2);
    g.textAlign = 'left';
    return;
  }

  const px = playX(), sh = shift(), [rlo, rhi] = S.range;
  const X = t => px + (t - pos) * PPS;
  const tMin = pos - (px - GUT) / PPS, tMax = pos + (W - px) / PPS;
  const lo = Math.min(S.minMidi + sh, rlo) - 2, hi = Math.max(S.maxMidi + sh, rhi) + 2;
  const rh = (H - TOP - BOT) / (hi - lo + 1);
  const Y = m => TOP + (hi - m) * rh; // top edge of a pitch row; fractional pitches land in between
  const isBlack = m => [1, 3, 6, 8, 10].includes(((m % 12) + 12) % 12);

  // pitch rows; the comfortable range is the lit band
  for (let m = lo; m <= hi; m++) {
    const inRange = m >= rlo && m <= rhi;
    g.fillStyle = inRange ? (isBlack(m) ? '#1c2a3a' : '#223347') : (isBlack(m) ? '#15171d' : '#191c23');
    g.fillRect(GUT, Y(m), W - GUT, rh + 0.5);
    if (((m % 12) + 12) % 12 === 0) { g.fillStyle = '#39405280'; g.fillRect(GUT, Y(m) + rh, W - GUT, 1); }
  }
  g.fillStyle = '#5dd39e';
  g.fillRect(GUT, Y(rhi), W - GUT, 1);
  g.fillRect(GUT, Y(rlo) + rh, W - GUT, 1);

  if (S.loop) { g.fillStyle = '#ffd16622'; g.fillRect(X(S.loop[0]), 0, (S.loop[1] - S.loop[0]) * PPS, H); }
  for (const t of S.loop ?? (S.pendingA != null ? [S.pendingA] : [])) { g.fillStyle = '#ffd166'; g.fillRect(X(t), 0, 1.5, H); }

  // original singer's pitch curve (shows slides and vibrato behind the note blocks)
  g.strokeStyle = '#ffffff38';
  g.lineWidth = 1.5;
  g.beginPath();
  let pen = false;
  for (let i = Math.max(0, Math.floor(tMin / S.an.hop)); i < Math.min(S.an.f0.length, tMax / S.an.hop); i++) {
    const v = S.an.f0[i];
    if (v == null) { pen = false; continue; }
    const x = X(i * S.an.hop), y = Y(v + sh - 0.5);
    pen ? g.lineTo(x, y) : g.moveTo(x, y);
    pen = true;
  }
  g.stroke();

  // target notes, each labelled with its scientific pitch name
  g.font = `600 ${clamp(rh - 1, 8, 12)}px system-ui`;
  for (const n of S.an.notes) {
    if (n.t + n.d < tMin || n.t > tMax) continue;
    const m = n.midi + sh, x = X(n.t), w = Math.max(2, n.d * PPS - 1), active = pos >= n.t && pos < n.t + n.d;
    const inRange = m >= rlo && m <= rhi;
    g.fillStyle = inRange ? (active ? '#9cc8ff' : '#4f9cff') : (active ? '#ffc09c' : '#ff8a4f');
    g.fillRect(x, Y(m) + 1, w, rh - 2);
    const label = noteName(m, S.flats);
    if (w > g.measureText(label).width + 6 && rh >= 9) { g.fillStyle = '#08101c'; g.fillText(label, x + 3, Y(m) + rh / 2 + 0.5); }
    else if (w > 10) { g.fillStyle = '#c9d4ea'; g.fillText(label, x, Y(m) - 6); }
  }

  // what you sang: green when it matches the target note (same octave), yellow otherwise
  const dotW = PPS / SUNG_RATE + 0.5;
  for (let i = Math.max(0, Math.floor(tMin * SUNG_RATE)); i < Math.min(S.sung.length, tMax * SUNG_RATE); i++) {
    const v = S.sung[i];
    if (Number.isNaN(v)) continue;
    const target = noteAt(i / SUNG_RATE);
    g.fillStyle = target && Math.abs(v - target.midi - sh) <= 0.5 ? '#5dff9b' : '#ffe14f';
    g.fillRect(X(i / SUNG_RATE), Y(v - 0.5) - 1.5, dotW, 3);
  }

  // chords (top strip) and lyrics (bottom strip), on the same time axis as the notes
  g.fillStyle = '#161922';
  g.fillRect(0, 0, W, TOP);
  g.fillRect(0, H - BOT, W, BOT);
  g.font = '600 13px system-ui';
  for (const c of S.an.chords) {
    if (c.t + c.d < tMin || c.t > tMax) continue;
    g.fillStyle = '#39405a';
    g.fillRect(X(c.t), 4, 1, TOP - 8);
    g.fillStyle = pos >= c.t && pos < c.t + c.d ? '#ffd166' : '#b9c0d0';
    g.fillText(transposeChord(c.label, S.semis, S.flats), X(c.t) + 5, TOP / 2 + 1);
  }
  let lastEnd = -Infinity;
  for (const w of S.an.words) {
    if (w.t < tMin - 3 || w.t > tMax) continue;
    const now = pos >= w.t && pos < w.t + w.d;
    g.font = `${now ? '700 ' : ''}15px system-ui`;
    const x = Math.max(X(w.t), lastEnd + 5); // nudge right rather than overprint in fast passages
    g.fillStyle = now ? '#ffd166' : '#d5d9e3';
    g.fillText(w.w, x, H - BOT / 2);
    lastEnd = x + g.measureText(w.w).width;
  }

  // pitch labels gutter
  g.fillStyle = '#161922';
  g.fillRect(0, 0, GUT, H);
  g.font = `${clamp(rh, 9, 12)}px system-ui`;
  g.textAlign = 'right';
  for (let m = lo; m <= hi; m++) {
    const isC = ((m % 12) + 12) % 12 === 0;
    if (isBlack(m) || (rh < 9 && !isC && m !== rlo && m !== rhi)) continue;
    g.fillStyle = m === rlo || m === rhi ? '#5dd39e' : isC ? '#e6e8ee' : '#7d8597';
    g.fillText(noteName(m, S.flats), GUT - 6, Y(m) + rh / 2 + 0.5);
  }
  g.textAlign = 'left';

  g.fillStyle = '#ffffff';
  g.fillRect(px, 0, 1.5, H);
  if (sungMidi != null) {
    g.fillStyle = '#5dff9b';
    g.beginPath();
    g.arc(px, clamp(Y(sungMidi - 0.5), TOP, H - BOT), 5, 0, 2 * Math.PI);
    g.fill();
  }
}

let dragT = null;
const rollTime = e => currentPos() + (e.offsetX - playX()) / PPS;
cv.addEventListener('pointerdown', e => { if (S.an) dragT = rollTime(e); });
cv.addEventListener('pointerup', e => {
  if (dragT == null) return;
  const a = dragT, b = rollTime(e);
  dragT = null;
  if (e.shiftKey && Math.abs(b - a) > 0.2) setLoop([clamp(Math.min(a, b), 0, S.an.duration), clamp(Math.max(a, b), 0, S.an.duration)]);
  else seek(a);
});

// The line being sung, large above the roll, with the next one underneath.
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
    $('line').replaceChildren(...(line?.words ?? []).flatMap(w => {
      const span = document.createElement('span');
      span.textContent = w.w;
      return [span, ' '];
    }));
    $('nextLine').textContent = lines[show + 1]?.words.map(w => w.w).join(' ') ?? '';
    if (!lines.length) $('nextLine').textContent = 'No lyrics were found for this song';
  }
  line?.words.forEach((w, k) => {
    const span = $('line').children[k];
    span.classList.toggle('sung', pos >= w.t + w.d);
    span.classList.toggle('now', pos >= w.t && pos < w.t + w.d);
  });
}

function frame() {
  requestAnimationFrame(frame);
  const pos = currentPos();
  if (S.playing && (pos >= S.an.duration || (S.recording && S.loop && pos >= S.loop[1]))) stop();

  let sungMidi = null;
  if (S.analyser) {
    S.analyser.getFloatTimeDomainData(S.micBuf);
    const hz = detectPitch(S.micBuf, ctx.sampleRate);
    if (hz) {
      sungMidi = hzToMidi(hz) - (S.tune || 0);
      const nearest = Math.round(sungMidi), cents = Math.round((sungMidi - nearest) * 100);
      $('sung').textContent = `${noteName(nearest, S.flats)} ${cents >= 0 ? '+' : ''}${cents}¢`;
      const t = pos - latency() * S.speed; // you sang this against what you heard a moment ago
      if (S.playing && t >= 0) S.sung[Math.floor(t * SUNG_RATE)] = sungMidi;
    } else $('sung').textContent = '–';
  }

  if (S.an) {
    const n = S.playing ? noteAt(pos) : null;
    if (n) guideOsc.frequency.setValueAtTime(midiToHz(n.midi + shift() + S.tune), ctx.currentTime);
    if (n && n !== S.guideNote) guideEnv.gain.setValueAtTime(0.05, ctx.currentTime); // re-strike, so repeated notes are heard as separate
    S.guideNote = n;
    guideEnv.gain.setTargetAtTime(n ? 0.3 : 0, ctx.currentTime, 0.015);
    $('time').textContent = `${fmt(pos)} / ${fmt(S.an.duration)}`;
    if (document.activeElement !== $('seek')) $('seek').value = pos;
    showLyrics(pos);
  }
  draw(pos, sungMidi);
}

applyMix();
refresh();
frame();
