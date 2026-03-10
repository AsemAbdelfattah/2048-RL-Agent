// ═══════════════════════════════════════════════════════════════
// CHALLENGE AI MODE — Split-screen human vs AI
// Human board: fully client-side (instant response)
// AI board: async server updates (non-blocking)
// ═══════════════════════════════════════════════════════════════

let vsHumanRenderer, vsAiRenderer;
let vsSessionId = null;
let vsHumanBoard, vsAiBoard;
let vsHumanScore = 0, vsAiScore = 0;
let vsMoveCount = 0;
let vsGameOver = false;
let vsHumanMilestones, vsAiMilestones;

// Animation lock — only blocks for the slide animation duration
let vsAnimLock = false;

// Async AI pipeline
let vsAiQueue = 0;       // number of AI moves to fetch
let vsAiFetching = false; // true while processing the queue
let vsAiPrefetch = null;  // in-flight prefetch promise
let vsHumanDone = false;
let vsAiDone = false;

const BOARD_SIZE_VS = 400;

// Cached DOM refs for stats
let _vsStatEls = null;
function _getVsStatEls() {
  if (!_vsStatEls) {
    _vsStatEls = {
      humanScore: document.getElementById('vs-human-score'),
      humanMax:   document.getElementById('vs-human-max'),
      humanMoves: document.getElementById('vs-human-moves'),
      aiScore:    document.getElementById('vs-ai-score'),
      aiMax:      document.getElementById('vs-ai-max'),
      aiMoves:    document.getElementById('vs-ai-moves'),
    };
  }
  return _vsStatEls;
}

function initVersus() {
  vsHumanRenderer = new BoardRenderer('versus-human-board', { size: BOARD_SIZE_VS });
  vsAiRenderer = new BoardRenderer('versus-ai-board', { size: BOARD_SIZE_VS });
  newVersusGame();
}

async function newVersusGame() {
  vsGameOver = false;
  vsAnimLock = false;
  vsHumanDone = false;
  vsAiDone = false;
  vsAiQueue = 0;
  vsAiFetching = false;
  vsAiPrefetch = null;
  vsHumanScore = 0;
  vsAiScore = 0;
  vsMoveCount = 0;
  vsHumanMilestones = new Set();
  vsAiMilestones = new Set();

  document.getElementById('versus-human-gameover').classList.remove('visible');
  document.getElementById('versus-ai-gameover').classList.remove('visible');
  closeVersusResult();

  try {
    const resp = await apiFetch('/api/game/new', { method: 'POST' });
    const data = await resp.json();

    vsSessionId = data.session_id;
    vsHumanBoard = data.board;
    vsAiBoard = data.board.map(r => [...r]);

    vsHumanRenderer.setBoard(vsHumanBoard);
    vsAiRenderer.setBoard(vsAiBoard);
    updateVsStats();
  } catch (e) {
    console.error('Failed to create game:', e);
  }
}

function updateVsStats() {
  const els = _getVsStatEls();
  els.humanScore.textContent = formatNumber(vsHumanScore);
  els.humanMax.textContent = maxTile(vsHumanBoard || emptyBoard());
  els.humanMoves.textContent = vsMoveCount;
  els.aiScore.textContent = formatNumber(vsAiScore);
  els.aiMax.textContent = maxTile(vsAiBoard || emptyBoard());
  els.aiMoves.textContent = vsMoveCount;
}

// ── Human move (fully client-side, instant) ─────────────────

function versusHumanMove(action) {
  if (vsAnimLock || vsGameOver) return;
  if (!vsSessionId) return;

  const legal = getLegalActions(vsHumanBoard);
  if (!legal.includes(action)) return;

  // Scale animation lock with queue depth — shorter when AI needs to catch up
  const animDur = vsAiQueue > 1 ? Math.max(40, Math.round(ANIM_MS * 0.4)) : ANIM_MS;
  vsAnimLock = true;
  setTimeout(() => { vsAnimLock = false; }, animDur);

  // Apply move using client-side engine
  const oldHuman = copyBoard(vsHumanBoard);
  const { board: newBoard, score } = moveBoard(vsHumanBoard, action);
  vsHumanBoard = newBoard;
  vsHumanScore += score;

  // Spawn tile client-side
  const spawnPos = spawnTile(vsHumanBoard);

  // Animate immediately (slide + spawn)
  vsHumanRenderer.animateMove(oldHuman, action, vsHumanBoard, spawnPos, animDur);

  vsMoveCount++;
  updateVsStats();
  checkMilestones();

  // Check human game over
  if (getLegalActions(vsHumanBoard).length === 0) {
    vsHumanDone = true;
    document.getElementById('versus-human-gameover').classList.add('visible');
    checkVersusEnd();
  }

  // Queue an async AI move
  enqueueAiMove();
}

// ── Async AI pipeline (non-blocking) ────────────────────────

function fetchAiMove() {
  return apiFetch('/api/game/ai-move', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: vsSessionId }),
  }).then(r => r.json());
}

function enqueueAiMove() {
  vsAiQueue++;
  if (!vsSessionId) return; // session not ready yet
  // Start prefetching immediately so it runs in parallel with human's animation
  if (!vsAiPrefetch && !vsAiFetching) {
    vsAiPrefetch = fetchAiMove();
  }
  if (vsAiFetching) return; // queue will drain when current fetch completes
  drainAiQueue();
}

async function drainAiQueue() {
  vsAiFetching = true;

  while (vsAiQueue > 0 && !vsAiDone) {
    vsAiQueue--;

    if (!vsSessionId) { vsAiFetching = false; return; }

    try {
      // Use prefetch if available, otherwise fetch fresh
      const dataPromise = vsAiPrefetch || fetchAiMove();
      vsAiPrefetch = null;

      const data = await dataPromise;

      // Animate AI board
      if (data.ai_action >= 0) {
        const oldAi = copyBoard(vsAiBoard);
        vsAiBoard = data.ai_board;
        vsAiScore = data.ai_score;

        // Scale animation: shorter when queue is backed up
        const animDur = vsAiQueue > 0 ? Math.max(40, Math.round(ANIM_MS * 0.4)) : ANIM_MS;
        vsAiRenderer.animateMove(
          oldAi, data.ai_action, vsAiBoard,
          data.ai_spawn ? [data.ai_spawn[0], data.ai_spawn[1]] : null,
          animDur
        );

        // If more moves queued, prefetch next while animation plays,
        // then wait for animation to finish before applying
        if (vsAiQueue > 0 && !vsAiDone) {
          vsAiPrefetch = fetchAiMove();
          await new Promise(resolve => setTimeout(resolve, animDur + 10));
        }
      }

      updateVsStats();
      checkMilestones();

      if (data.ai_game_over) {
        vsAiDone = true;
        document.getElementById('versus-ai-gameover').classList.add('visible');
        checkVersusEnd();
      }
    } catch (e) {
      console.error('AI move error:', e);
    }
  }

  vsAiFetching = false;
}

// ── Game over ───────────────────────────────────────────────

function checkVersusEnd() {
  if (!vsHumanDone && !vsAiDone) return;
  vsGameOver = true;
  setTimeout(showVersusResult, ANIM_MS + 50);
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

  announce(`${title} Your score: ${formatNumber(humanScore)}. AI score: ${formatNumber(aiScore)}.`);

  document.getElementById('vs-result-title').textContent = title;
  document.getElementById('vs-result-human').textContent = formatNumber(humanScore);
  document.getElementById('vs-result-ai').textContent = formatNumber(aiScore);
  const resultEl = document.getElementById('versus-result');
  resultEl.classList.add('visible');

  // Focus the play again button for keyboard users
  const playAgainBtn = resultEl.querySelector('.btn');
  if (playAgainBtn) playAgainBtn.focus();
}

function closeVersusResult() {
  document.getElementById('versus-result').classList.remove('visible');
}

// ── Keyboard ─────────────────────────────────────────────────

function handleVersusKey(e) {
  // Close result dialog on Escape
  if (e.key === 'Escape') {
    const resultEl = document.getElementById('versus-result');
    if (resultEl.classList.contains('visible')) {
      closeVersusResult();
      return;
    }
  }

  switch (e.key) {
    case 'ArrowUp':    e.preventDefault(); versusHumanMove(0); break;
    case 'ArrowRight': e.preventDefault(); versusHumanMove(1); break;
    case 'ArrowDown':  e.preventDefault(); versusHumanMove(2); break;
    case 'ArrowLeft':  e.preventDefault(); versusHumanMove(3); break;
    case 'n': case 'N': newVersusGame(); break;
  }
}
