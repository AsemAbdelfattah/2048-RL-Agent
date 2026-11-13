// ═══════════════════════════════════════════════════════════════
// CHALLENGE AI MODE — Split-screen human vs AI
// ═══════════════════════════════════════════════════════════════

let vsHumanRenderer, vsAiRenderer;
let vsSessionId = null;
let vsHumanBoard, vsAiBoard;
let vsHumanScore = 0, vsAiScore = 0;
let vsMoveCount = 0;
let vsGameOver = false;
let vsProcessing = false;
let vsHumanMilestones, vsAiMilestones;

const BOARD_SIZE_VS = 320;
const IS_TOUCH = window.matchMedia('(pointer: coarse)').matches;
const MOVE_HINT = IS_TOUCH ? 'Swipe the boards or use the arrows' : 'Use arrow keys to play';

function initVersus() {
  vsHumanRenderer = new BoardRenderer('versus-human-board', { size: BOARD_SIZE_VS });
  vsAiRenderer = new BoardRenderer('versus-ai-board', { size: BOARD_SIZE_VS });
  enableSwipe(document.querySelector('#versus-mode .versus-container'), versusHumanMove);
}

// ── Swipe gestures (touch screens) ───────────────────────────
// Swipes anywhere over the two boards move the human board.

function enableSwipe(el, onMove) {
  if (!el) return;
  const MIN_DIST = 30;
  let startX = 0, startY = 0, tracking = false;

  el.addEventListener('touchstart', (e) => {
    if (e.touches.length !== 1) { tracking = false; return; }
    startX = e.touches[0].clientX;
    startY = e.touches[0].clientY;
    tracking = true;
  }, { passive: true });

  // Stop the page from scrolling while a swipe is in progress
  el.addEventListener('touchmove', (e) => {
    if (tracking) e.preventDefault();
  }, { passive: false });

  el.addEventListener('touchend', (e) => {
    if (!tracking) return;
    tracking = false;
    const dx = e.changedTouches[0].clientX - startX;
    const dy = e.changedTouches[0].clientY - startY;
    if (Math.max(Math.abs(dx), Math.abs(dy)) < MIN_DIST) return;
    if (Math.abs(dx) > Math.abs(dy)) onMove(dx > 0 ? 1 : 3);
    else onMove(dy > 0 ? 2 : 0);
  });
}

async function readError(resp, fallback) {
  try {
    const body = await resp.json();
    return body.error || fallback;
  } catch (e) {
    return fallback;
  }
}

async function newVersusGame() {
  vsGameOver = false;
  vsProcessing = false;
  vsHumanScore = 0;
  vsAiScore = 0;
  vsMoveCount = 0;
  vsHumanMilestones = new Set();
  vsAiMilestones = new Set();

  document.getElementById('versus-human-gameover').classList.remove('visible');
  document.getElementById('versus-ai-gameover').classList.remove('visible');
  closeVersusResult();

  setVsStatus('human', MOVE_HINT);

  try {
    const resp = await fetch('/api/game/new', { method: 'POST' });
    if (!resp.ok) {
      setVsStatus('gameover', await readError(resp, 'Could not start a game'));
      return;
    }
    const data = await resp.json();

    vsSessionId = data.session_id;
    vsHumanBoard = data.board;
    vsAiBoard = data.board.map(r => [...r]);

    vsHumanRenderer.setBoard(vsHumanBoard);
    vsAiRenderer.setBoard(vsAiBoard);
    updateVsStats();
  } catch (e) {
    console.error('Failed to create game:', e);
    setVsStatus('gameover', 'Failed to connect to server');
  }
}

function updateVsStats() {
  document.getElementById('vs-human-score').textContent = formatNumber(vsHumanScore);
  document.getElementById('vs-human-max').textContent = maxTile(vsHumanBoard || emptyBoard());
  document.getElementById('vs-ai-score').textContent = formatNumber(vsAiScore);
  document.getElementById('vs-ai-max').textContent = maxTile(vsAiBoard || emptyBoard());
  document.getElementById('vs-moves').textContent = vsMoveCount;
}

function setVsStatus(type, msg) {
  const bar = document.getElementById('vs-status');
  bar.className = 'status-bar ' + type;
  bar.textContent = msg;
}

async function versusHumanMove(action) {
  if (vsProcessing || vsGameOver || !vsSessionId) return;

  // Client-side check
  const legal = getLegalActions(vsHumanBoard);
  if (!legal.includes(action)) return;

  vsProcessing = true;
  setVsStatus('ai', 'AI is thinking...');

  try {
    const resp = await fetch('/api/game/move', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        session_id: vsSessionId,
        human_action: action,
      }),
    });

    if (!resp.ok) {
      vsProcessing = false;
      if (resp.status === 404) {
        vsSessionId = null;
        setVsStatus('gameover', 'This game expired \u2014 press New Game');
      } else {
        setVsStatus('human', await readError(resp, MOVE_HINT));
      }
      return;
    }

    const data = await resp.json();

    // Animate human board
    const oldHuman = copyBoard(vsHumanBoard);
    vsHumanBoard = data.human_board;
    vsHumanScore = data.human_score;
    vsHumanRenderer.animateMove(
      oldHuman, action, vsHumanBoard,
      data.human_spawn ? [data.human_spawn[0], data.human_spawn[1]] : null
    );

    // After human animation, animate AI board
    setTimeout(() => {
      if (data.ai_action >= 0) {
        const oldAi = copyBoard(vsAiBoard);
        vsAiBoard = data.ai_board;
        vsAiScore = data.ai_score;
        vsAiRenderer.animateMove(
          oldAi, data.ai_action, vsAiBoard,
          data.ai_spawn ? [data.ai_spawn[0], data.ai_spawn[1]] : null
        );
      }

      vsMoveCount = data.move_count;
      updateVsStats();
      checkMilestones();

      if (data.game_over) {
        vsGameOver = true;
        if (data.human_game_over) {
          document.getElementById('versus-human-gameover').classList.add('visible');
        }
        if (data.ai_game_over || data.game_over) {
          document.getElementById('versus-ai-gameover').classList.add('visible');
        }
        showVersusResult();
      } else {
        setVsStatus('human', 'Your turn \u2014 ' + MOVE_HINT.toLowerCase());
      }

      vsProcessing = false;
    }, ANIM_MS + 60);

  } catch (e) {
    console.error('Versus move error:', e);
    vsProcessing = false;
    setVsStatus('gameover', 'Connection error');
  }
}

function checkMilestones() {
  const milestones = [256, 512, 1024, 2048, 4096];
  const humanMax = maxTile(vsHumanBoard);
  const aiMax = maxTile(vsAiBoard);

  milestones.forEach(m => {
    if (humanMax >= m && !vsHumanMilestones.has(m)) {
      vsHumanMilestones.add(m);
      flashMilestone('versus-human-board');
    }
    if (aiMax >= m && !vsAiMilestones.has(m)) {
      vsAiMilestones.add(m);
      flashMilestone('versus-ai-board');
    }
  });
}

function flashMilestone(boardId) {
  const el = document.getElementById(boardId);
  el.classList.remove('milestone-flash');
  void el.offsetWidth;
  el.classList.add('milestone-flash');
}

function showVersusResult() {
  const humanScore = vsHumanScore;
  const aiScore = vsAiScore;

  let title;
  if (humanScore > aiScore) {
    title = 'You Win!';
    document.getElementById('vs-result-title').style.color = 'var(--accent)';
  } else if (aiScore > humanScore) {
    title = 'AI Wins!';
    document.getElementById('vs-result-title').style.color = 'var(--accent-2)';
  } else {
    title = "It's a Tie!";
    document.getElementById('vs-result-title').style.color = 'var(--text)';
  }

  document.getElementById('vs-result-title').textContent = title;
  document.getElementById('vs-result-human').textContent = formatNumber(humanScore);
  document.getElementById('vs-result-ai').textContent = formatNumber(aiScore);
  document.getElementById('versus-result').classList.add('visible');
  setVsStatus('gameover', `Game Over! ${title}`);
}

function closeVersusResult() {
  document.getElementById('versus-result').classList.remove('visible');
}

// ── Keyboard ─────────────────────────────────────────────────

function handleVersusKey(e) {
  switch (e.key) {
    case 'ArrowUp':    e.preventDefault(); versusHumanMove(0); break;
    case 'ArrowRight': e.preventDefault(); versusHumanMove(1); break;
    case 'ArrowDown':  e.preventDefault(); versusHumanMove(2); break;
    case 'ArrowLeft':  e.preventDefault(); versusHumanMove(3); break;
    case 'n': case 'N': newVersusGame(); break;
  }
}
