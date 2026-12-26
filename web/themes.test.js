import assert from 'node:assert/strict';
import test from 'node:test';
import { DEFAULT_THEME, THEME_NAMES, THEMES, getTheme, glintState, noteSweepFraction, pitchState } from './themes.js';

test('exposes the 3 spec themes with exact sampled tokens and fallback', () => {
  assert.equal(DEFAULT_THEME, 'orbit');
  assert.deepEqual(THEME_NAMES, ['orbit', 'dark', 'oto']);
  assert.equal(THEMES.orbit.bg, '#F5F6F2');
  assert.equal(THEMES.orbit.pitchOk, '#2D55B8');
  assert.equal(THEMES.orbit.f0OnNote, '#F5F6F2');
  assert.equal(THEMES.dark.bg, '#0F100E');
  assert.equal(THEMES.dark.pitchOk, '#DCEEFF');
  assert.equal(THEMES.dark.f0OnNote, '#0F100E');
  assert.equal(THEMES.oto.bg, '#E0E5E3');
  assert.equal(THEMES.oto.pitchOk, '#4768BF');
  assert.equal(THEMES.oto.fadePast, true);
  assert.equal(THEMES.orbit.fadePast, false);
  // Review Focus #1: unknown/null/empty theme names fall back safely to orbit
  assert.equal(getTheme('bogus'), THEMES.orbit);
  assert.equal(getTheme(null), THEMES.orbit);
  assert.equal(getTheme(undefined), THEMES.orbit);
});

test('pitchState implements target-relative grading with neutral idle', () => {
  // Review Focus #2: idle when paused/instrumental or no voice detected
  assert.equal(pitchState(null, 60), 'idle');
  assert.equal(pitchState(60.02, null), 'idle');
  assert.equal(pitchState(60.49, 60), 'ok');
  assert.equal(pitchState(59.5, 60), 'ok');
  assert.equal(pitchState(60.51, 60), 'off');
  assert.equal(pitchState(58.9, 60), 'off');
});

test('noteSweepFraction clamps cleanly across before, during, and after note', () => {
  const n = { t: 10, d: 2 };
  assert.equal(noteSweepFraction(9.5, n), 0);
  assert.equal(noteSweepFraction(10, n), 0);
  assert.equal(noteSweepFraction(11, n), 0.5);
  assert.equal(noteSweepFraction(12.5, n), 1);
  assert.equal(noteSweepFraction(10, { t: 10, d: 0 }), 1);
});

test('glintState eases out over 220ms and guards invalid/reduced-motion cases', () => {
  // Review Focus #3: null onset, negative delta, expired, or reducedMotion -> null
  assert.equal(glintState(1000, null, false), null);
  assert.equal(glintState(990, 1000, false), null);
  assert.equal(glintState(1221, 1000, false), null);
  assert.equal(glintState(1050, 1000, true), null);
  const start = glintState(1000, 1000, false);
  const mid = glintState(1110, 1000, false);
  assert.ok(start && mid);
  assert.equal(start.r, 3);
  assert.ok(mid.r > start.r && mid.r < 14);
  assert.ok(mid.alpha < start.alpha && mid.alpha > 0);
});
