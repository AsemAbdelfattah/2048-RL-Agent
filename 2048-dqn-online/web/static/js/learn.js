// ═══════════════════════════════════════════════════════════════
// HOW IT WORKS — The interactive parts of the explanation
// ═══════════════════════════════════════════════════════════════

/** Create an element with a class name and children (or text). */
function make(tag, className, ...children) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  el.append(...children);
  return el;
}

// ── One-hot encoding: pick a channel, see its cells ──────────

// Follows the strategy described on the page: biggest tile top right, top row in order
const SAMPLE_BOARD = [
  [4,  128,  512, 1024],
  [2,   32,   64,  256],
  [0,    8,   16,  128],
  [2,    0,    4,   64],
];

function initEncodingDemo() {
  const cells = SAMPLE_BOARD.flat();
  const board = document.getElementById('encoding-board');
  board.append(...cells.map(value => {
    const cell = make('div', '', String(value || ''));
    cell.dataset.value = value;
    return cell;
  }));

  const channels = [...new Set(cells)].sort((a, b) => a - b).map(value => {
    const grid = make('span', 'channel-grid', ...cells.map(v => make('i', v === value ? 'on' : '')));
    const button = make('button', 'channel', value === 0 ? 'Empty' : String(value), grid);
    button.addEventListener('click', () => select(button.getAttribute('aria-pressed') === 'true' ? null : value));
    return { value, button };
  });
  document.getElementById('channel-grid').append(...channels.map(c => c.button));

  function select(chosen) {
    channels.forEach(({ value, button }) => button.setAttribute('aria-pressed', String(value === chosen)));
    board.classList.toggle('filtered', chosen !== null);
    [...board.children].forEach((cell, i) => cell.classList.toggle('on', cells[i] === chosen));
  }
  select(4);
}

// ── The spread of values the network predicts for each move ──

const BINS = 25;

async function initSpreads() {
  const container = document.getElementById('spreads');
  let data;
  try {
    data = await fetchMove(SAMPLE_BOARD);
  } catch (e) {
    container.replaceChildren(make('p', '', 'The predictions couldn\u2019t be loaded.'));
    return;
  }

  // All charts share one scale so they can be compared. A few guesses lie far
  // out, so the scale covers the middle 90% and the end bars collect the rest.
  const all = Object.values(data.quantiles).flat().sort((a, b) => a - b);
  const lo = all[Math.floor(all.length * 0.05)];
  const hi = all[Math.floor(all.length * 0.95)];
  const binOf = q => Math.min(BINS - 1, Math.max(0, Math.floor((q - lo) / (hi - lo || 1) * BINS)));

  container.replaceChildren(...['Up', 'Right', 'Down', 'Left'].map((name, action) => {
    const quantiles = data.quantiles[action];
    const picked = action === data.action;
    // The rules only allow Down when nothing else is possible
    const note = quantiles
      ? `average ${data.biased_values[action].toFixed(0)}, looking ahead ${data.scores[action].toFixed(0)}`
      : data.legal.includes(action) ? 'ruled out' : 'not possible';

    const counts = new Array(BINS).fill(0);
    (quantiles || []).forEach(q => counts[binOf(q)]++);
    const most = Math.max(1, ...counts);
    const bins = make('div', 'bins', ...counts.map(n => {
      const bar = make('i', '');
      bar.style.height = `${n / most * 100}%`;
      return bar;
    }));
    bins.setAttribute('aria-hidden', 'true');
    const ends = make('div', 'ends', make('span', '', `${lo.toFixed(0)} or less`), make('span', '', `${hi.toFixed(0)} or more`));
    return make('figure', picked ? 'spread picked' : 'spread',
      make('figcaption', '', make('strong', '', picked ? `${name}, picked` : name), make('span', '', note)), bins, ends);
  }));
}

// ── Version details ──────────────────────────────────────────

async function initVersions() {
  let versions;
  try {
    ({ versions } = await apiFetch('/api/training-history'));
  } catch (e) {
    return; // apiFetch has told the visitor; the text below covers every version
  }

  const buttons = versions.map(v => {
    const button = make('button', '', String(v.version));
    button.setAttribute('aria-label', `Version ${v.version}`);
    button.addEventListener('click', () => show(v));
    return button;
  });
  document.getElementById('versions').append(...buttons);

  function show(v) {
    buttons.forEach((button, i) => button.setAttribute('aria-pressed', String(versions[i] === v)));
    const text = {
      title: `Version ${v.version}: ${v.name}`,
      description: v.description,
      stats: `Over fresh games: average ${formatNumber(v.avg_score)}, best ${formatNumber(v.best_score)}, highest tile ${v.max_tile}. The network has ${formatNumber(v.params)} parameters.`,
      insight: v.key_insight,
      techniques: `Uses: ${v.techniques.join(', ')}.`,
    };
    for (const [id, value] of Object.entries(text)) document.getElementById(`vd-${id}`).textContent = value;
  }
  show(versions[versions.length - 1]);
}

// ── Highlight the section being read ─────────────────────────

/** The last section that starts in the top third of the window. */
function initSectionNav() {
  const sections = [...document.querySelectorAll('.explain-section')];
  const nav = document.querySelector('.explain-nav');
  let current = null;

  function update() {
    const atBottom = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2;
    const started = sections.filter(s => s.getBoundingClientRect().top <= window.innerHeight / 3);
    const section = atBottom ? sections[sections.length - 1] : started[started.length - 1] || sections[0];
    if (section === current) return;
    current = section;

    nav.querySelectorAll('a').forEach(link => {
      const active = link.hash === `#${section.id}`;
      link.classList.toggle('active', active);
      if (active) {
        link.setAttribute('aria-current', 'true');
        nav.scrollTo({ left: link.offsetLeft - nav.offsetLeft - 12 }); // the phone layout scrolls sideways
      } else {
        link.removeAttribute('aria-current');
      }
    });
  }

  window.addEventListener('scroll', update, { passive: true });
  update();
}

initEncodingDemo();
initSpreads();
initVersions();
initSectionNav();
