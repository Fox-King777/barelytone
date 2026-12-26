import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import * as themes from './themes.js';

const css = () => fs.readFileSync(new URL('./style.css', import.meta.url), 'utf8');
const app = () => fs.readFileSync(new URL('./app.js', import.meta.url), 'utf8');

test('Important #1: liveTargetMidi returns null when paused so paused mic check stays neutral idle', () => {
  assert.equal(typeof themes.liveTargetMidi, 'function', 'liveTargetMidi must be exported from web/themes.js');
  const target = { midi: 64, t: 10, d: 1 };
  assert.equal(themes.liveTargetMidi(target, false, 0), null);
  assert.equal(themes.pitchState(60, themes.liveTargetMidi(target, false, 0)), 'idle');
  assert.equal(themes.liveTargetMidi(target, true, -2), 62);
  assert.equal(themes.pitchState(62.1, themes.liveTargetMidi(target, true, -2)), 'ok');
  assert.match(app(), /liveTargetMidi\(/);
});

test('Important #2: main allows vertical scrolling instead of clipping short viewports', () => {
  const m = css().match(/\nmain\s*\{([^}]+)\}/);
  assert.ok(m, 'main rule not found');
  assert.match(m[1], /overflow-y:\s*auto/);
  assert.doesNotMatch(m[1], /overflow:\s*hidden/);
});

test('Important #3: expanded .mixer-drawer does not clip wrapped channel rows at 160px', () => {
  const m = css().match(/\.mixer-drawer\s*\{([^}]+)\}/);
  assert.ok(m, '.mixer-drawer rule not found');
  assert.doesNotMatch(m[1], /max-height:\s*160px/);
  assert.match(m[1], /grid-template-rows:\s*1fr|overflow-y:\s*auto/);
});

test('Important #4: Escape closes #setupPopover even when focused inside its inputs', () => {
  const src = app();
  const keydown = src.slice(src.indexOf("document.addEventListener('keydown'"));
  const escPop = keydown.indexOf("e.code === 'Escape'");
  const inputGuard = keydown.indexOf("e.target.matches('input:not([type=range]):not([type=file])");
  assert.ok(escPop > 0 && inputGuard > 0);
  assert.ok(escPop < inputGuard, 'Escape handler for #setupPopover must run before the generic input early-return');
});

test('Important #5: collapsed drawers set inert so keyboard focus skips hidden controls', () => {
  const src = app();
  assert.match(src, /\$\('libraryDrawer'\)\.inert\s*=\s*!open/);
  assert.match(src, /\$\('mixerDrawer'\)\.inert\s*=\s*!open/);
});

test('Cache-busting & cohesive mono typography across HTML, CSS, and canvas lyrics', () => {
  const html = fs.readFileSync(new URL('./index.html', import.meta.url), 'utf8');
  assert.match(html, /href="style\.css\?v=\d+"/);
  assert.match(html, /src="app\.js\?v=\d+"/);
  const style = css();
  assert.match(style, /#libraryDrawer\.collapsed\s*\{[^}]*border-right-width:\s*0/);
  assert.match(style, /#line\s*\{[^}]*font-family:\s*var\(--mono\)/);
  assert.match(style, /#title\s*\{[^}]*font-family:\s*var\(--mono\)/);
  assert.doesNotMatch(app(), /T\.sans/);
});
