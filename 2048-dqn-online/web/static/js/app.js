// ═══════════════════════════════════════════════════════════════
// APP — Navigation, keyboard routing, shared state
// ═══════════════════════════════════════════════════════════════

let currentMode = 'learn';
let demoInited = false;
let versusInited = false;
let learnInited = false;

function switchMode(mode) {
  currentMode = mode;

  document.querySelectorAll('.nav-tab').forEach(t => {
    t.classList.remove('active');
    t.setAttribute('aria-selected', 'false');
    t.setAttribute('tabindex', '-1');
  });
  const activeTab = document.querySelector(`.nav-tab[data-mode="${mode}"]`);
  activeTab.classList.add('active');
  activeTab.setAttribute('aria-selected', 'true');
  activeTab.setAttribute('tabindex', '0');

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

// ── Tab keyboard navigation (arrow keys between tabs) ────────

document.addEventListener('DOMContentLoaded', () => {
  const tablist = document.querySelector('[role="tablist"]');
  if (tablist) {
    tablist.addEventListener('keydown', (e) => {
      const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));
      const currentIdx = tabs.indexOf(document.activeElement);
      if (currentIdx === -1) return;

      let newIdx;
      if (e.key === 'ArrowRight' || e.key === 'ArrowDown') {
        e.preventDefault();
        newIdx = (currentIdx + 1) % tabs.length;
      } else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') {
        e.preventDefault();
        newIdx = (currentIdx - 1 + tabs.length) % tabs.length;
      } else if (e.key === 'Home') {
        e.preventDefault();
        newIdx = 0;
      } else if (e.key === 'End') {
        e.preventDefault();
        newIdx = tabs.length - 1;
      } else {
        return;
      }

      tabs[newIdx].focus();
      tabs[newIdx].click();
    });
  }

  initLearn();
  learnInited = true;

  // Preload demo and versus so a game is ready when the user switches tabs
  initDemo();
  demoInited = true;
  initVersus();
  versusInited = true;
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
    // Handle swipes on the versus section (human board area or touch controls)
    const versusSection = document.getElementById('versus-mode');
    if (!versusSection || !versusSection.contains(e.target)) return;
    // Don't capture swipes on buttons
    if (e.target.closest('button, select, input')) return;
    touchStartX = e.touches[0].clientX;
    touchStartY = e.touches[0].clientY;
  }, { passive: true });

  document.addEventListener('touchend', (e) => {
    if (currentMode !== 'versus' || touchStartX === 0) return;
    const versusSection = document.getElementById('versus-mode');
    if (!versusSection || !versusSection.contains(e.target)) return;

    const dx = e.changedTouches[0].clientX - touchStartX;
    const dy = e.changedTouches[0].clientY - touchStartY;
    const absDx = Math.abs(dx);
    const absDy = Math.abs(dy);
    const threshold = 30;

    if (Math.max(absDx, absDy) < threshold) return;

    let action;
    if (absDx > absDy) {
      action = dx > 0 ? 1 : 3; // right : left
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

// ── Toast notifications ──────────────────────────────────────

function showToast(message, type = 'error', duration = 4000) {
  const container = document.getElementById('toast-container');
  if (!container) return;

  const toast = document.createElement('div');
  toast.className = `toast toast-${type}`;
  toast.setAttribute('role', type === 'error' ? 'alert' : 'status');
  toast.innerHTML = `<span class="toast-icon" aria-hidden="true">${type === 'error' ? '\u26A0' : type === 'success' ? '\u2713' : '\u24D8'}</span><span class="toast-msg">${message}</span>`;
  container.appendChild(toast);

  requestAnimationFrame(() => toast.classList.add('visible'));

  setTimeout(() => {
    toast.classList.remove('visible');
    toast.addEventListener('transitionend', () => toast.remove());
  }, duration);
}

async function apiFetch(url, options = {}) {
  let resp;
  try {
    resp = await fetch(url, options);
  } catch (e) {
    showToast('Network error \u2014 check your connection', 'error');
    throw e;
  }

  if (!resp.ok) {
    let msg = `Server error (${resp.status})`;
    try {
      const body = await resp.clone().json();
      if (body.error) msg = body.error;
    } catch (_) {}

    if (resp.status === 503) {
      showToast('AI model not loaded \u2014 train a model first', 'error', 6000);
    } else if (resp.status === 404) {
      showToast('Session expired \u2014 start a new game', 'error');
    } else {
      showToast(msg, 'error');
    }
    throw new Error(msg);
  }

  return resp;
}

// ── Utility ──────────────────────────────────────────────────

function formatNumber(n) {
  return n.toLocaleString();
}

// ── Screen reader announcements ─────────────────────────────

function announce(message) {
  const el = document.getElementById('sr-announcements');
  if (!el) return;
  el.textContent = '';
  requestAnimationFrame(() => { el.textContent = message; });
}
