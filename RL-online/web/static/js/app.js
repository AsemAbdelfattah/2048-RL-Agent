// ═══════════════════════════════════════════════════════════════
// Helpers shared by the other scripts, and the links in the header
// ═══════════════════════════════════════════════════════════════

const REDUCED_MOTION = window.matchMedia('(prefers-reduced-motion: reduce)');

function wait(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

function formatNumber(n) {
  return n.toLocaleString('en');
}

/** Say something to screen readers only. */
function announce(message) {
  document.getElementById('announcer').textContent = message;
}

function showToast(message) {
  const container = document.getElementById('toasts');
  if ([...container.children].some(el => el.textContent === message)) return; // don't stack repeats

  const toast = document.createElement('div');
  toast.className = 'toast';
  toast.textContent = message;
  container.append(toast);
  requestAnimationFrame(() => toast.classList.add('visible'));
  setTimeout(() => {
    toast.classList.remove('visible');
    setTimeout(() => toast.remove(), 300);
  }, 4000);
}

// ── Server calls ─────────────────────────────────────────────

/** Fetch JSON, telling the visitor if it fails. */
async function apiFetch(url, options) {
  let resp;
  try {
    resp = await fetch(url, options);
  } catch (e) {
    showToast('Can\u2019t reach the server. Check your connection.');
    throw e;
  }
  if (resp.ok) return resp.json();

  const { error } = await resp.json().catch(() => ({}));
  const message = resp.status === 503
    ? 'The agent isn\u2019t available right now.'
    : error || `Server error (${resp.status})`;
  showToast(message);
  throw new Error(error || message);
}

/** Ask the AI for its move on a board: { action, legal, scores, quantiles, … } */
function fetchMove(board) {
  return apiFetch('/api/move', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ board }),
  });
}

// ── Mark the section being read in the header ────────────────

/** The last linked section that starts in the top third of the window. */
function initSectionNav() {
  const nav = document.querySelector('.site-header nav');
  const links = [...nav.querySelectorAll('a[href^="#"]')];
  const sections = links.map(link => document.querySelector(link.hash));
  let current;

  function update() {
    const atBottom = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2;
    const started = sections.filter(s => s.getBoundingClientRect().top <= window.innerHeight / 3).length;
    const link = links[atBottom ? links.length - 1 : started - 1];   // none while the top of the page shows
    if (link === current) return;
    current?.removeAttribute('aria-current');
    link?.setAttribute('aria-current', 'true');
    current = link;
    nav.scrollTo({ left: link ? link.offsetLeft - nav.offsetLeft - 12 : 0 });   // on phones the links scroll sideways
  }

  window.addEventListener('scroll', update, { passive: true });
  update();
}

initSectionNav();
