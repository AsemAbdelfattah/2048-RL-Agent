// ═══════════════════════════════════════════════════════════════
// The interactive parts of the explanation
// ═══════════════════════════════════════════════════════════════

/** Create an element with a class name and children (or text). */
function make(tag, className, ...children) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  el.append(...children);
  return el;
}

// ── One-hot encoding: pick a channel, see its cells ──────────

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

// ── The points the network expects after each move ────────────

async function initExpectations() {
  const container = document.getElementById('expectations');
  let data;
  try {
    data = await fetchMove(SAMPLE_BOARD);
  } catch (e) {
    container.replaceWith(make('p', '', 'The predictions couldn\u2019t be loaded.'));
    return;
  }
  // The page already holds a row for each move, so nothing below jumps when the numbers arrive
  [...container.children].forEach((row, action) => {
    const score = data.scores[action];
    if (action === data.action) row.querySelector('dt').append(', chosen');
    row.querySelector('dd').textContent = score === undefined ? 'Not possible' : formatNumber(Math.round(score));
  });
}

initEncodingDemo();
initExpectations();
