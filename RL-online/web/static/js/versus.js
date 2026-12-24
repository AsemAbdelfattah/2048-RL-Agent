// ═══════════════════════════════════════════════════════════════
// YOU AGAINST THE AI
// Both boards run in the browser. The AI plays one move for each of
// yours; the server is only asked which move it would pick.
// The arrow keys and swipes play only between Start and scrolling on.
// The rest of the time they scroll the page.
// ═══════════════════════════════════════════════════════════════

const AI_RETRIES = 3;

const vsBoards = document.querySelector('.versus');
const startButton = document.getElementById('btn-start');
const resultDialog = document.getElementById('versus-result');

let vsGameId = 0;          // changes with every new game, so late replies are dropped
let vsHuman, vsAi;         // { board, score, moves, stuck, renderer, overlay, scoreEl }
let vsAnimLock = false;    // true while the player's tiles are sliding
let vsAiBusy = false;      // true while the AI is catching up
let vsActive = false;      // true while the keys and swipes belong to the game

function createVsPlayer(side) {
  return {
    renderer: new BoardRenderer(`versus-${side}-board`),
    overlay: document.getElementById(`versus-${side}-gameover`),
    scoreEl: document.getElementById(`vs-${side}-score`),
  };
}

function newVersusGame() {
  vsGameId++;
  vsAnimLock = false;
  vsAiBusy = false;
  resultDialog.close();

  const start = emptyBoard();
  spawnTile(start);
  spawnTile(start);
  for (const player of [vsHuman, vsAi]) {
    Object.assign(player, { board: copyBoard(start), score: 0, moves: 0, stuck: false });
    player.overlay.classList.remove('visible');
    player.renderer.setBoard(player.board);
  }
  showVsScores();
}

/** Give the arrow keys and swipes to the game, or back to the page. */
function setVsActive(on) {
  const over = vsHuman.stuck || vsAi.stuck;
  vsActive = on && !over;
  startButton.hidden = on || over;
  document.getElementById('start-label').textContent = vsHuman.moves ? 'Keep playing' : 'Start';
  if (vsActive) vsHuman.renderer.container.focus({ preventScroll: true });
}

function startVersus() {
  newVersusGame();
  setVsActive(true);
}

function showVsScores() {
  vsHuman.scoreEl.textContent = formatNumber(vsHuman.score);
  vsAi.scoreEl.textContent = formatNumber(vsAi.score);

  const { moves } = vsHuman;
  const lead = vsHuman.score - vsAi.score;
  const standing = lead === 0 ? 'level' : `${formatNumber(Math.abs(lead))} ${lead > 0 ? 'ahead' : 'behind'}`;
  document.getElementById('vs-status').textContent = moves === 0 ? ''
    : `${formatNumber(moves)} ${moves === 1 ? 'move' : 'moves'} so far. You are ${standing}.`;
}

/** Slide, merge and spawn on one player's board. */
function applyVsMove(player, action, duration) {
  const before = player.board;
  const { board, score } = moveBoard(before, action);
  const spawn = spawnTile(board);
  player.board = board;
  player.score += score;
  player.moves++;
  player.renderer.animateMove(before, action, board, spawn, duration);
  showVsScores();

  player.stuck = getLegalActions(board).length === 0;
  player.overlay.classList.toggle('visible', player.stuck);
}

// ── The player's move ────────────────────────────────────────

function versusHumanMove(action) {
  if (vsAnimLock || vsHuman.stuck || vsAi.stuck) return;
  if (!getLegalActions(vsHuman.board).includes(action)) return;

  // Shorter slides while the AI is behind, so fast play stays fluid
  const duration = vsHuman.moves - vsAi.moves > 1 ? ANIM_MS * 0.4 : ANIM_MS;
  const game = vsGameId;
  vsAnimLock = true;
  setTimeout(() => { if (game === vsGameId) vsAnimLock = false; }, duration);

  applyVsMove(vsHuman, action, duration);
  playAiMoves();
}

// ── The AI's moves ───────────────────────────────────────────

/** Play AI moves until it has made as many as the player, then end the game if it's over. */
async function playAiMoves() {
  if (vsAiBusy) return; // the running loop will pick up the new move
  vsAiBusy = true;
  const game = vsGameId;
  let failures = 0;

  while (vsAi.moves < vsHuman.moves && !vsAi.stuck) {
    let action;
    try {
      ({ action } = await fetchMove(vsAi.board));
    } catch (e) {
      if (game !== vsGameId) return;
      if (++failures > AI_RETRIES) break; // try again on the player's next move
      await wait(1000 * failures);
      if (game !== vsGameId) return;
      continue;
    }
    if (game !== vsGameId) return;
    failures = 0;

    const behind = vsHuman.moves - vsAi.moves > 1;
    const duration = behind ? ANIM_MS * 0.4 : ANIM_MS;
    applyVsMove(vsAi, action, duration);
    if (behind) {
      await wait(duration + 10);
      if (game !== vsGameId) return;
    }
  }

  vsAiBusy = false;
  if (vsHuman.stuck || vsAi.stuck) {
    await wait(ANIM_MS + 50);
    if (game === vsGameId) showVersusResult();
  }
}

// ── Game over ───────────────────────────────────────────────

function showVersusResult() {
  const lead = vsHuman.score - vsAi.score;
  document.getElementById('vs-result-title').textContent =
    lead > 0 ? 'You win' : lead < 0 ? 'The agent wins' : 'A tie';

  const loser = vsHuman.stuck ? vsHuman : vsAi;
  document.getElementById('vs-result-reason').textContent =
    `${loser === vsHuman ? 'Your game' : 'The agent\u2019s game'} ended after ${formatNumber(loser.moves)} moves. The higher score wins.`;
  document.getElementById('vs-result-human').textContent = formatNumber(vsHuman.score);
  document.getElementById('vs-result-ai').textContent = formatNumber(vsAi.score);
  setVsActive(false);
  resultDialog.showModal();
}

// ── Keyboard, swipes and buttons ─────────────────────────────

const ARROW_ACTIONS = { ArrowUp: 0, ArrowRight: 1, ArrowDown: 2, ArrowLeft: 3 };
const SWIPE_MIN_PX = 30;

document.addEventListener('keydown', (e) => {
  // Leave the page's own keys, browser shortcuts and the result dialog alone
  if (!vsActive || e.ctrlKey || e.metaKey || e.altKey || resultDialog.open) return;
  if (e.key in ARROW_ACTIONS) {
    e.preventDefault();
    versusHumanMove(ARROW_ACTIONS[e.key]);
  } else if (e.key.toLowerCase() === 'n' && !e.repeat) {
    startVersus();
  } else if (e.key === 'Escape') {
    setVsActive(false);
  }
});

// Touch events keep going to the element they started on, so listening on
// the board covers swipes that end outside it and ignores all others.
function initSwipe(board) {
  let start = null;
  board.addEventListener('touchstart', (e) => {
    start = e.touches.length === 1 ? { x: e.touches[0].clientX, y: e.touches[0].clientY } : null;
  }, { passive: true });
  board.addEventListener('touchcancel', () => { start = null; });
  board.addEventListener('touchend', (e) => {
    if (!start) return;
    const dx = e.changedTouches[0].clientX - start.x;
    const dy = e.changedTouches[0].clientY - start.y;
    start = null;
    if (Math.max(Math.abs(dx), Math.abs(dy)) < SWIPE_MIN_PX) return;
    e.preventDefault();
    if (Math.abs(dx) > Math.abs(dy)) versusHumanMove(dx > 0 ? 1 : 3); // right : left
    else versusHumanMove(dy > 0 ? 2 : 0);                             // down : up
  });
}

document.querySelectorAll('.touch-controls button').forEach(button => {
  button.addEventListener('click', () => versusHumanMove(Number(button.dataset.action)));
});
document.getElementById('btn-new-game').addEventListener('click', startVersus);
document.getElementById('btn-play-again').addEventListener('click', startVersus);
startButton.addEventListener('click', () => {
  setVsActive(true);
  vsBoards.scrollIntoView({ block: 'nearest' });
});
// "Play" links lead straight into the game
document.querySelectorAll('a[href="#play"]').forEach(link => {
  link.addEventListener('click', () => setVsActive(true));
});

// Scrolling past the boards, or tabbing to another part of the page, gives the keys back
new IntersectionObserver(([entry]) => { if (!entry.isIntersecting) setVsActive(false); }).observe(vsBoards);
document.addEventListener('focusin', (e) => {
  if (vsActive && !document.getElementById('play').contains(e.target)) setVsActive(false);
});

// ── Start ────────────────────────────────────────────────────

vsHuman = createVsPlayer('human');
vsAi = createVsPlayer('ai');
initSwipe(vsHuman.renderer.container);
newVersusGame();
