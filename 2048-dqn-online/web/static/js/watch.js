// ═══════════════════════════════════════════════════════════════
// THE AI PLAYING, with every move it weighs up
// Opens on a recorded stretch of a real game, just before it makes
// 32768, then plays on from there with moves from the server.
// ═══════════════════════════════════════════════════════════════

// [board, move picked, points expected from each move (0 = impossible), possible moves, network playing].
// A board is 16 hex digits, row by row: 0 is empty, 1 is a 2, 2 is a 4 … f is 32768.
const RECORDED = [
  ['10216432a987bcde', 3, [1157, 159467, 0, 171259], [0, 1, 3], 6],
  ['12116432a987bcde', 3, [0, 167541, 0, 174576], [1, 3], 6],
  ['12216432a987bcde', 1, [0, 175964, 0, 170443], [1, 3], 6],
  ['11316432a987bcde', 1, [453, 176568, 169782, 168654], [0, 1, 2, 3], 6],
  ['22316432a987bcde', 1, [465, 174009, 160910, 172753], [0, 1, 2, 3], 6],
  ['13316432a987bcde', 3, [431, 139486, 160504, 174234], [0, 1, 2, 3], 6],
  ['14116432a987bcde', 2, [-453, 168742, 177438, 174490], [0, 1, 2, 3], 6],
  ['11116532a987bcde', 3, [0, 163904, 0, 177968], [1, 3], 6],
  ['22016532a987bcde', 1, [180, 180667, 0, 179009], [0, 1, 3], 6],
  ['01316532a987bcde', 2, [-147, 0, 182093, 176064], [0, 2, 3], 6],
  ['01116542a987bcde', 1, [202, 183051, 0, 182857], [0, 1, 3], 6],
  ['01126542a987bcde', 2, [226, 183235, 186763, 130458], [0, 1, 2, 3], 6],
  ['01126543a987bcde', 1, [404, 203132, 0, 122068], [0, 1, 3], 6],
  ['20226543a987bcde', 1, [-265, 203131, 0, 104460], [0, 1, 3], 6],
  ['01236543a987bcde', 2, [223, 0, 203154, 1811], [0, 2, 3], 6],
  ['21206544a987bcde', 1, [1252, 202938, 0, 176317], [0, 1, 3], 6],
  ['12120655a987bcde', 1, [310, 203006, 196848, 175428], [0, 1, 2, 3], 6],
  ['12120166a987bcde', 1, [-82, 203140, 201457, 164089], [0, 1, 2, 3], 6],
  ['12121017a987bcde', 2, [1032, 202305, 202986, 169913], [0, 1, 2, 3], 6],
  ['00012222a988bcde', 3, [-26, 110922, 0, 202416], [0, 1, 3], 6],
  ['10003310a990bcde', 3, [1340, 40003, 0, 202013], [0, 1, 3], 6],
  ['10024100aa00bcde', 3, [-225, 10023, 198715, 201285], [0, 1, 2, 3], 6],
  ['12004100b001bcde', 3, [3568, 51406, 198784, 198790], [0, 1, 2, 3], 6],
  ['12004110b100bcde', 2, [4339, 45416, 199052, 198613], [0, 1, 2, 3], 6],
  ['000112004210ccde', 1, [1309, 194779, 194743, 167804], [0, 1, 2, 3], 6],
  ['0001101204210dde', 1, [8781, 185882, 175797, 185614], [0, 1, 2, 3], 6],
  ['00010022242100ee', 3, [154947, 170020, 165576, 170193], [0, 1, 2, 3], 6],
  ['100030102421f000', 0, [137554, 137285, 137402, 137419], [0, 1, 2, 3], 6],
  ['141130202100f000', 2, [137385, 137241, 137399, 137057], [0, 1, 2, 3], 6],
  ['110030002410f121', 0, [137409, 137228, 137283, 137317], [0, 1, 2, 3], 6],
  ['111134202100f100', 0, [137446, 136600, 137236, 137268], [0, 1, 2, 3], 6],
  ['111134202200f100', 3, [0, 137003, 137279, 137363], [1, 2, 3], 6],
  ['221034203000f100', 2, [136917, 135770, 137473, 137342], [0, 1, 2, 3], 6],
  ['000022004411f120', 3, [136835, 136192, 137419, 137429], [0, 1, 2, 3], 6],
  ['001030005200f120', 2, [136932, 136273, 137454, 137370], [0, 1, 2, 3], 6]
];
const RECORDED_START = { moves: 14904, score: 387240 };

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
  const [, action, scores, legal, network] = RECORDED[i];
  return { action, legal, network, scores: Object.fromEntries(scores.map((s, a) => [a, s]).filter(([, s]) => s)) };
}

// ── What's on screen ─────────────────────────────────────────

function showStatus(extra = '') {
  const top = maxTile(game.board);
  const made = top >= 2048 ? ` Highest tile ${top}.` : '';
  const turn = game.network && !extra ? ` Network ${game.network} of 7 is playing.` : '';
  document.getElementById('watch-status').textContent =
    `Move ${formatNumber(game.moves + 1)}. Score ${formatNumber(game.score)}.${turn}${made}${extra}`;
}

function showOptions(picked) {
  const { action, scores, legal } = game.options;
  optionViews.forEach(({ el, verdict, renderer }, a) => {
    const possible = legal.includes(a);
    const allowed = a in scores;       // version 10 may not press Down unless it has to
    const gap = scores[action] - scores[a];
    verdict.textContent = !possible ? 'Not possible'
      : !allowed ? 'Ruled out'
      : a === action ? (picked ? 'Chosen' : 'Best')
      : gap < 0.5 ? 'Equal' : `${formatNumber(Math.round(gap))} fewer`;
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
  current.network = options.network;
  if (current === game) showStatus();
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
  announce(`Game over. The agent scored ${formatNumber(game.score)} points. Highest tile: ${maxTile(game.board)}.`);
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

game = { board: decodeBoard(RECORDED[0][0]), ...RECORDED_START, recordedAt: 0, options: recordedOptions(0), network: RECORDED[0][4] };
nowRenderer.setBoard(game.board);
showStatus();
showOptions(REDUCED_MOTION.matches);
if (!REDUCED_MOTION.matches) play();
