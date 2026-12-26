/** Instrument themes and pure telemetry helpers shared with Canvas 2D rendering. */

export const DEFAULT_THEME = 'orbit';
export const THEME_NAMES = Object.freeze(['orbit', 'dark', 'oto']);

export const THEMES = Object.freeze({
  orbit: Object.freeze({
    bg: '#F5F6F2',
    panel: '#EEEEE9',
    roll: '#F4F5F3',
    rowAlt: '#E5E7E5',
    line: '#CFD4D1',
    lineSoft: '#DFE3E0',
    ink: '#1A1C1F',
    dim: '#767D80',
    noteFill: '#B6CAE8',
    noteStroke: '#5878C8',
    noteActive: '#5878C8',
    notePast: '#B6CAE8',
    pitchOk: '#2D55B8',
    pitchOff: '#C8584F',
    oob: '#C8584F',
    rec: '#C84B42',
    f0: '#364873',
    f0OnNote: '#F5F6F2',
    playhead: '#1A1C1F',
    loopTint: 'rgba(88,120,200,0.10)',
    loopEdge: '#5878C8',
    mono: '"IBM Plex Mono", ui-monospace, "SF Mono", monospace',
    sans: '"IBM Plex Sans", system-ui, -apple-system, sans-serif',
    fadePast: false,
  }),
  dark: Object.freeze({
    bg: '#0F100E',
    panel: '#151714',
    roll: '#121412',
    rowAlt: '#181B18',
    line: '#272B27',
    lineSoft: '#1E211E',
    ink: '#E8ECE9',
    dim: '#767D78',
    noteFill: '#2B3B4D',
    noteStroke: '#6888A8',
    noteActive: '#84A8CE',
    notePast: '#2B3B4D',
    pitchOk: '#DCEEFF',
    pitchOff: '#C96A5E',
    oob: '#B56258',
    rec: '#D95B52',
    f0: '#B6CBE2',
    f0OnNote: '#0F100E',
    playhead: '#EEF2EF',
    loopTint: 'rgba(132,168,206,0.12)',
    loopEdge: '#84A8CE',
    mono: '"Geist Mono", ui-monospace, "SF Mono", monospace',
    sans: '"Geist", system-ui, -apple-system, sans-serif',
    fadePast: false,
  }),
  oto: Object.freeze({
    bg: '#E0E5E3',
    panel: '#D8DFDC',
    roll: '#E6EAE8',
    rowAlt: '#D8DFDD',
    line: '#BFC7C4',
    lineSoft: '#CDD4D1',
    ink: '#191C1B',
    dim: '#6C7471',
    noteFill: '#8E9794',
    noteStroke: '#5A6260',
    noteActive: '#191C1B',
    notePast: '#A2ABA8',
    pitchOk: '#4768BF',
    pitchOff: '#C2534B',
    oob: '#B84A42',
    rec: '#B84A42',
    f0: '#191C1B',
    f0OnNote: '#E6EAE8',
    playhead: '#191C1B',
    loopTint: 'rgba(25,28,27,0.08)',
    loopEdge: '#191C1B',
    mono: '"Fragment Mono", ui-monospace, "SF Mono", monospace',
    sans: '"Instrument Sans", system-ui, -apple-system, sans-serif',
    fadePast: true,
  }),
});

export function getTheme(name) {
  return Object.hasOwn(THEMES, name) ? THEMES[name] : THEMES[DEFAULT_THEME];
}

/** Target-relative pitch grading with neutral idle when no target note is active. */
export function pitchState(sungMidi, targetMidi) {
  if (sungMidi == null || targetMidi == null || Number.isNaN(sungMidi) || Number.isNaN(targetMidi)) return 'idle';
  return Math.abs(sungMidi - targetMidi) <= 0.5 ? 'ok' : 'off';
}

/** Active target MIDI for live mic grading: null when paused so mic checks stay neutral. */
export function liveTargetMidi(note, playing, shift) {
  return playing && note ? note.midi + shift : null;
}

/** Fraction [0, 1] of a note swept by the playhead at time `pos`. */
export function noteSweepFraction(pos, note) {
  if (!note || note.d <= 0) return pos >= (note?.t ?? 0) ? 1 : 0;
  return Math.min(1, Math.max(0, (pos - note.t) / note.d));
}

/** Expanding 220ms ease-out ring on note onset; null when inactive or reduced-motion. */
export function glintState(nowMs, onsetMs, reducedMotion = false) {
  if (reducedMotion || onsetMs == null) return null;
  const elapsed = nowMs - onsetMs;
  if (elapsed < 0 || elapsed > 220) return null;
  const p = elapsed / 220;
  const eased = 1 - (1 - p) ** 3;
  return { r: 3 + eased * 11, alpha: 0.45 * (1 - p) };
}
