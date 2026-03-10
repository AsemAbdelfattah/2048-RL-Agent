// ═══════════════════════════════════════════════════════════════
// APP — Navigation, keyboard routing, shared state
// ═══════════════════════════════════════════════════════════════

let currentMode = 'demo';
let demoInited = false;
let versusInited = false;
let learnInited = false;

function switchMode(mode) {
  currentMode = mode;

  document.querySelectorAll('.nav-tab').forEach(t => t.classList.remove('active'));
  document.querySelector(`.nav-tab[data-mode="${mode}"]`).classList.add('active');

  document.querySelectorAll('.mode-section').forEach(s => s.classList.remove('active'));
  document.getElementById(mode + '-mode').classList.add('active');

  if (mode === 'demo' && !demoInited) { initDemo(); demoInited = true; }
  if (mode === 'versus' && !versusInited) { initVersus(); versusInited = true; }
  if (mode === 'learn' && !learnInited) { initLearn(); learnInited = true; }
}

// ── Keyboard routing ─────────────────────────────────────────

document.addEventListener('keydown', (e) => {
  if (currentMode === 'demo') {
    handleDemoKey(e);
  } else if (currentMode === 'versus') {
    handleVersusKey(e);
  }
});

// ── Init first mode on load ──────────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
  initDemo();
  demoInited = true;
});

// ── Responsive board scaling ─────────────────────────────────

window.addEventListener('resize', () => {
  if (demoInited && demoRenderer) demoRenderer._fitToParent();
  if (demoInited && replayRenderer) replayRenderer._fitToParent();
  if (versusInited && vsHumanRenderer) vsHumanRenderer._fitToParent();
  if (versusInited && vsAiRenderer) vsAiRenderer._fitToParent();
});

// ── Utility ──────────────────────────────────────────────────

function formatNumber(n) {
  return n.toLocaleString();
}
