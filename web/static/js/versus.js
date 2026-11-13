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

function initVersus() {
  vsHumanRenderer = new BoardRenderer('versus-human-board', { size: BOARD_SIZE_VS });
  vsAiRenderer = new BoardRenderer('versus-ai-board', { size: BOARD_SIZE_VS });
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

  setVsStatus('human', 'Use arrow keys to play');

  try {
    const resp = await fetch('/api/game/new', { method: 'POST' });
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
      setVsStatus('human', 'Use arrow keys to play');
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
        setVsStatus('human', 'Your turn \u2014 use arrow keys');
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
