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

  // Refit boards after tab switch (container may have changed width from display:none)
  requestAnimationFrame(() => {
    if (mode === 'demo') {
      if (demoRenderer) demoRenderer._fitToParent();
      if (replayRenderer) replayRenderer._fitToParent();
    } else if (mode === 'versus') {
      if (vsHumanRenderer) vsHumanRenderer._fitToParent();
      if (vsAiRenderer) vsAiRenderer._fitToParent();
    }
  });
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

// ── Orientation change handler ───────────────────────────────

window.addEventListener('orientationchange', () => {
  setTimeout(() => {
    if (demoInited && demoRenderer) demoRenderer._fitToParent();
    if (demoInited && replayRenderer) replayRenderer._fitToParent();
    if (versusInited && vsHumanRenderer) vsHumanRenderer._fitToParent();
    if (versusInited && vsAiRenderer) vsAiRenderer._fitToParent();
  }, 200);
});

// ── Swipe gesture support for versus mode ───────────────────

(function() {
  let touchStartX = 0;
  let touchStartY = 0;

  document.addEventListener('touchstart', (e) => {
    if (currentMode !== 'versus') return;
    // Only handle swipes on/near the human board
    const humanBoard = document.querySelector('.versus-player.human .board-container');
    if (!humanBoard || !humanBoard.contains(e.target)) return;
    touchStartX = e.touches[0].clientX;
    touchStartY = e.touches[0].clientY;
  }, { passive: true });

  document.addEventListener('touchend', (e) => {
    if (currentMode !== 'versus' || touchStartX === 0) return;
    const humanBoard = document.querySelector('.versus-player.human .board-container');
    if (!humanBoard || !humanBoard.contains(e.target)) return;

    const dx = e.changedTouches[0].clientX - touchStartX;
    const dy = e.changedTouches[0].clientY - touchStartY;
    const absDx = Math.abs(dx);
    const absDy = Math.abs(dy);
    const threshold = 30;

    if (Math.max(absDx, absDy) < threshold) return;

    let action;
    if (absDx > absDy) {
      action = dx > 0 ? 3 : 1; // right : left
    } else {
      action = dy > 0 ? 2 : 0; // down : up
    }

    e.preventDefault();
    if (typeof versusHumanMove === 'function') {
      versusHumanMove(action);
    }
    touchStartX = 0;
    touchStartY = 0;
  }, { passive: false });
})();

// ── Utility ──────────────────────────────────────────────────

function formatNumber(n) {
  return n.toLocaleString();
}
