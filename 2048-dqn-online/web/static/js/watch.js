// ═══════════════════════════════════════════════════════════════
// MAIN PAGE — The AI playing, with every move it weighs up
// Opens on a recorded stretch of a real game, just before it makes
// 2048, then plays on from there with moves from the server.
// ═══════════════════════════════════════════════════════════════

// [board, move picked, score of each move (0 = ruled out or impossible), possible moves].
// A board is 16 hex digits, row by row: 0 is empty, 1 is a 2, 2 is a 4 … b is 2048.
const RECORDED = [
  ['579a366830010100', 0, [397.7, 394.0, 0, 394.1], [0, 1, 2, 3]],
  ['579a466801010010', 0, [395.1, 393.4, 0, 394.3], [0, 1, 2, 3]],
  ['579a466801110001', 0, [397.4, 394.2, 0, 394.6], [0, 1, 2, 3]],
  ['579a466801120100', 0, [397.6, 392.2, 0, 396.2], [0, 1, 2, 3]],
  ['579a466802120100', 3, [0, 393.7, 0, 395.3], [1, 2, 3]],
  ['579a478021201100', 0, [398.2, 391.3, 0, 392.7], [0, 1, 2, 3]],
  ['589a428020201001', 0, [395.2, 394.0, 0, 392.2], [0, 1, 2, 3]],
  ['589a428120201100', 0, [395.9, 395.7, 0, 394.4], [0, 1, 2, 3]],
  ['589a428121211000', 0, [400.3, 397.7, 0, 0], [0, 1, 2]],
  ['589a428221221000', 1, [398.8, 399.0, 0, 397.0], [0, 1, 2, 3]],
  ['589a428202130011', 0, [398.8, 397.8, 0, 397.3], [0, 1, 2, 3]],
  ['589a438200230101', 1, [396.4, 397.2, 0, 395.6], [0, 1, 2, 3]],
  ['589a438201230002', 3, [0, 0, 0, 394.1], [2, 3]],
  ['589a438212302001', 0, [397.4, 396.6, 0, 394.3], [0, 1, 2, 3]],
  ['589a438212312010', 1, [0, 398.2, 0, 395.1], [1, 2, 3]],
  ['589a438212311021', 0, [400.7, 376.0, 0, 395.5], [0, 1, 2, 3]],
  ['589a438222321020', 0, [399.6, 399.4, 0, 397.7], [0, 1, 2, 3]],
  ['589a438322311020', 3, [0, 396.3, 0, 396.4], [1, 2, 3]],
  ['589a438333101201', 0, [403.2, 397.8, 0, 396.6], [0, 1, 2, 3]],
  ['589a448332111100', 1, [0, 400.6, 0, 400.6], [1, 2, 3]],
  ['589a058303221002', 3, [382.2, 397.5, 0, 398.9], [0, 1, 2, 3]],
  ['589a583033101200', 0, [403.4, 397.3, 0, 398.4], [0, 1, 2, 3]],
  ['699a333012100010', 1, [399.0, 399.3, 0, 385.1], [0, 1, 2, 3]],
  ['06aa003411210001', 1, [397.1, 399.9, 0, 382.3], [0, 1, 2, 3]],
  ['016b003402210001', 1, [397.4, 397.4, 0, 382.2], [0, 1, 2, 3]],
  ['016b003400311001', 0, [398.0, 397.9, 0, 382.1], [0, 1, 2, 3]],
  ['116b004410020000', 1, [396.9, 397.4, 0, 381.1], [0, 1, 2, 3]],
  ['026b000500120010', 0, [396.1, 395.4, 0, 378.7], [0, 1, 2, 3]]
];
const RECORDED_START = { moves: 942, score: 16248 };

const THINK_MS = 650;       // how long the options show before the pick, and the pick before the move
const FAST_MS = 150;

const nowRenderer = new BoardRenderer('now-board');
const optionViews = [0, 1, 2, 3].map(a => ({
  el: document.getElementById(`option-${a}`),
  verdict: document.querySelector(`#option-${a} .option-verdict`),
  renderer: new BoardRenderer(`option-board-${a}`),
}));
const playButton = document.getElementById('btn-play');
const speedButton = document.getElementById('btn-speed');

let game;                   // { board, score, moves, recordedAt, options }
let runId = 0;              // changes whenever play starts, stops or restarts, so late steps are dropped
let playing = false;
let fast = false;
let onScreen = true;

function decodeBoard(hex) {
  return hex.match(/.{4}/g).map(row => [...row].map(h => (h === '0' ? 0 : 2 ** parseInt(h, 16))));
}

/** The options in the recording, in the shape the server sends them. */
function recordedOptions(i) {
  const [, action, scores, legal] = RECORDED[i];
  return { action, legal, scores: Object.fromEntries(scores.map((s, a) => [a, s]).filter(([, s]) => s)) };
}

// ── What's on screen ─────────────────────────────────────────

function showStatus(extra = '') {
  const top = maxTile(game.board);
  const made = top >= 2048 ? ` It made ${top}.` : '';
  document.getElementById('watch-status').textContent =
    `Move ${formatNumber(game.moves + 1)}, ${formatNumber(game.score)} points.${made}${extra}`;
}

function showOptions(picked) {
  const { action, scores, legal } = game.options;
  optionViews.forEach(({ el, verdict, renderer }, a) => {
    const possible = legal.includes(a);
    const allowed = a in scores;       // the rules only allow Down when nothing else is possible
    const gap = scores[action] - scores[a];
    verdict.textContent = !possible ? 'Not possible'
      : !allowed ? 'Ruled out'
      : a === action ? (picked ? 'Picked' : 'Best')
      : gap < 0.05 ? 'Level' : `${gap.toFixed(1)} lower`;
    el.classList.toggle('out', !allowed);
    el.classList.toggle('picked', picked && a === action);
    renderer.setBoard(moveBoard(game.board, a).board);
  });
}

function setPlaying(on) {
  runId++;
  playing = on;
  playButton.textContent = on ? 'Pause' : 'Play';
}

// ── Playing ──────────────────────────────────────────────────

/** Work out the options for the current board, unless they are known already. */
async function think() {
  if (game.options) return;
  const current = game;
  const options = game.recordedAt < RECORDED.length
    ? recordedOptions(game.recordedAt)
    : await fetchMove(game.board);
  current.options = options;
}

/** Slide the picked move and bring in the next tile. */
function makeMove(duration) {
  const before = game.board;
  const { action } = game.options;
  const { board, score } = moveBoard(before, action);
  const next = RECORDED[game.recordedAt + 1];
  let spawn;
  if (next) {
    const after = decodeBoard(next[0]);
    spawn = [...Array(16).keys()].map(i => [i >> 2, i % 4]).find(([r, c]) => after[r][c] !== board[r][c]);
    game.board = after;
  } else {
    game.board = board;
    spawn = spawnTile(board);
  }
  game.score += score;
  game.moves++;
  game.recordedAt++;
  game.options = null;
  nowRenderer.animateMove(before, action, game.board, spawn, duration);
  showStatus();
}

const isOver = () => getLegalActions(game.board).length === 0;

function finish() {
  setPlaying(false);
  showStatus(' Game over.');
  announce(`Game over. The AI scored ${formatNumber(game.score)} points. Highest tile: ${maxTile(game.board)}.`);
}

async function play() {
  if (isOver()) startGame();
  setPlaying(true);
  const run = runId;
  try {
    while (true) {
      await think();
      if (run !== runId) return;
      showOptions(fast);
      if (!fast) {
        await wait(THINK_MS);
        if (run !== runId) return;
        showOptions(true);
      }
      await wait(fast ? FAST_MS : THINK_MS);
      while (document.hidden || !onScreen) await wait(300);   // don't play to an empty room
      if (run !== runId) return;
      makeMove(fast ? 80 : ANIM_MS);
      if (isOver()) return finish();
      await wait(fast ? 90 : ANIM_MS + 50);
      if (run !== runId) return;
    }
  } catch (e) {
    console.error('The AI could not move:', e);
    if (run === runId) setPlaying(false);
  }
}

/** Stop playing. A move may have just landed, so bring the options up to date with the board. */
async function pause() {
  setPlaying(false);
  const run = runId;
  await think().catch(() => {});      // apiFetch has told the visitor
  if (run === runId && game.options) showOptions(true);
}

/** One move at a time: play the pick on show, then show the next one. */
async function stepOnce() {
  if (playing) setPlaying(false);
  if (isOver()) return;
  const run = ++runId;
  try {
    await think();
    if (run !== runId) return;
    makeMove(ANIM_MS);
    if (isOver()) return finish();
    await think();
    if (run === runId) showOptions(true);
  } catch (e) {
    console.error('The AI could not move:', e);
  }
}

function startGame() {
  const board = emptyBoard();
  spawnTile(board);
  spawnTile(board);
  game = { board, score: 0, moves: 0, recordedAt: RECORDED.length, options: null };
  nowRenderer.setBoard(board);
  showStatus();
}

// ── Controls ─────────────────────────────────────────────────

playButton.addEventListener('click', () => (playing ? pause() : play()));
document.getElementById('btn-next').addEventListener('click', stepOnce);
document.getElementById('btn-new').addEventListener('click', () => {
  startGame();
  play();
});
speedButton.addEventListener('click', () => {
  fast = !fast;
  speedButton.setAttribute('aria-pressed', String(fast));
  if (!playing) play();
});
new IntersectionObserver(([entry]) => { onScreen = entry.isIntersecting; })
  .observe(document.querySelector('.decision'));

// ── Start ────────────────────────────────────────────────────

game = { board: decodeBoard(RECORDED[0][0]), ...RECORDED_START, recordedAt: 0, options: recordedOptions(0) };
nowRenderer.setBoard(game.board);
showStatus();
showOptions(REDUCED_MOTION.matches);
if (!REDUCED_MOTION.matches) play();
