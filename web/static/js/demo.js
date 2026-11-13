// ═══════════════════════════════════════════════════════════════
// WATCH AI MODE — Live AI play + Replay browser
// ═══════════════════════════════════════════════════════════════

let demoRenderer, replayRenderer;
let demoBoard, demoScore, demoMoves, demoPlaying, demoTimer;
let demoSpeed = 300;
let demoSubMode = 'live';

// Replay state
let replayData = null;
let replayIdx = 0;
let replayPlaying = false;
let replayTimer = null;
let replaySpeed = 300;

function initDemo() {
  demoRenderer = new BoardRenderer('demo-board', { size: 400 });
  replayRenderer = new BoardRenderer('replay-board', { size: 400 });
  newDemoGame();
  fetchReplayList();
}

// ── Sub-mode switching ───────────────────────────────────────

function setDemoSubMode(mode, tab) {
  demoSubMode = mode;
  document.querySelectorAll('.sub-tab').forEach(t => t.classList.remove('active'));
  if (tab) tab.classList.add('active');

  if (mode === 'live') {
    document.getElementById('demo-live').style.display = '';
    document.getElementById('demo-replay').style.display = 'none';
    stopDemoPlay();
  } else {
    document.getElementById('demo-live').style.display = 'none';
    document.getElementById('demo-replay').style.display = '';
    stopDemoPlay();
    stopReplayPlay();
  }
}

// ═══════════════════════════════════════════════════════════════
// LIVE AI PLAY
// ═══════════════════════════════════════════════════════════════

function newDemoGame() {
  stopDemoPlay();
  demoBoard = emptyBoard();
  spawnTile(demoBoard);
  spawnTile(demoBoard);
  demoScore = 0;
  demoMoves = 0;
  demoPlaying = false;
  demoRenderer.setBoard(demoBoard);
  updateDemoStats();
}

function updateDemoStats(actionName) {
  document.getElementById('demo-score').textContent = formatNumber(demoScore);
  document.getElementById('demo-max-tile').textContent = maxTile(demoBoard);
  document.getElementById('demo-moves').textContent = demoMoves;
  document.getElementById('demo-action').textContent = actionName || '-';
}

function toggleDemoPlay() {
  if (demoPlaying) {
    stopDemoPlay();
  } else {
    startDemoPlay();
  }
}

function startDemoPlay() {
  if (getLegalActions(demoBoard).length === 0) {
    newDemoGame();
  }
  demoPlaying = true;
  document.getElementById('btn-demo-play').innerHTML = '&#9646;&#9646; Pause';
  demoTick();
}

function stopDemoPlay() {
  demoPlaying = false;
  document.getElementById('btn-demo-play').innerHTML = '&#9654; Play';
  if (demoTimer) { clearTimeout(demoTimer); demoTimer = null; }
}

async function demoTick() {
  if (!demoPlaying) return;

  try {
    const resp = await fetch('/api/move', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ board: demoBoard }),
    });
    const data = await resp.json();

    if (!demoPlaying) return;

    if (data.action === -1) {
      stopDemoPlay();
      updateDemoStats('Game Over');
      return;
    }

    const oldBoard = copyBoard(demoBoard);
    const { board: movedBoard, score } = moveBoard(demoBoard, data.action);

    if (boardsEqual(movedBoard, demoBoard)) {
      stopDemoPlay();
      return;
    }

    demoBoard = copyBoard(movedBoard);
    const spawnPos = spawnTile(demoBoard);
    demoScore += score;
    demoMoves++;

    demoRenderer.animateMove(oldBoard, data.action, demoBoard, spawnPos);
    updateDemoStats(ACTION_ARROWS[data.action]);

    if (getLegalActions(demoBoard).length === 0) {
      stopDemoPlay();
      updateDemoStats('Game Over');
      return;
    }

    demoTimer = setTimeout(demoTick, demoSpeed);
  } catch (e) {
    console.error('Demo AI error:', e);
    stopDemoPlay();
  }
}


// ═══════════════════════════════════════════════════════════════
// REPLAY BROWSER
// ═══════════════════════════════════════════════════════════════

async function fetchReplayList() {
  try {
    const resp = await fetch('/api/replays');
    const files = await resp.json();
    const select = document.getElementById('episode-select');
    select.innerHTML = '';
    if (files.length === 0) {
      select.innerHTML = '<option value="">No replays found</option>';
      return;
    }
    files.forEach(f => {
      const ep = f.match(/\d+/)?.[0] || '?';
      const opt = document.createElement('option');
      opt.value = f;
      opt.textContent = `Episode ${ep}`;
      select.appendChild(opt);
    });
    loadReplay();
  } catch (e) {
    document.getElementById('episode-select').innerHTML =
      '<option value="">Failed to load replays</option>';
  }
}

async function loadReplay() {
  const select = document.getElementById('episode-select');
  const file = select.value;
  if (!file) return;

  stopReplayPlay();

  try {
    const resp = await fetch(`/api/replays/${file}`);
    replayData = await resp.json();
    replayIdx = 0;

    const timeline = document.getElementById('timeline');
    timeline.max = replayData.steps.length - 1;
    timeline.value = 0;

    document.getElementById('replay-final-score').textContent = formatNumber(replayData.final_score);
    showReplayFrame(false);
  } catch (e) {
    console.error('Failed to load replay:', e);
  }
}

function showReplayFrame(animate) {
  if (!replayData) return;
  const step = replayData.steps[replayIdx];

  if (animate && replayIdx > 0) {
    const prevStep = replayData.steps[replayIdx - 1];
    if (prevStep.action !== null && prevStep.action !== undefined) {
      const { board: movedBoard } = moveBoard(prevStep.board, prevStep.action);
      let spawnPos = null;
      for (let r = 0; r < 4; r++)
        for (let c = 0; c < 4; c++)
          if (movedBoard[r][c] === 0 && step.board[r][c] !== 0)
            spawnPos = [r, c];

      replayRenderer.animateMove(prevStep.board, prevStep.action, step.board, spawnPos);
    } else {
      replayRenderer.setBoard(step.board);
    }
  } else {
    replayRenderer.setBoard(step.board);
  }

  document.getElementById('replay-score').textContent = formatNumber(step.score);
  document.getElementById('replay-max-tile').textContent = step.max_tile;
  document.getElementById('replay-moves').textContent = `${replayIdx} / ${replayData.total_moves}`;
  document.getElementById('replay-action').textContent =
    step.action !== null && step.action !== undefined ? ACTION_ARROWS[step.action] : '-';
  document.getElementById('timeline').value = replayIdx;
  document.getElementById('timeline-label').textContent = `${replayIdx} / ${replayData.total_moves}`;
}

function replayStep(delta) {
  if (!replayData) return;
  const oldIdx = replayIdx;
  replayIdx = Math.max(0, Math.min(replayData.steps.length - 1, replayIdx + delta));
  if (replayIdx === oldIdx) return;
  showReplayFrame(delta === 1);
}

function seekReplay(val) {
  replayIdx = parseInt(val);
  showReplayFrame(false);
}

function toggleReplayPlay() {
  if (replayPlaying) stopReplayPlay();
  else startReplayPlay();
}

function startReplayPlay() {
  if (!replayData) return;
  replayPlaying = true;
  document.getElementById('btn-replay-play').innerHTML = '&#9646;&#9646; Pause';
  if (replayIdx >= replayData.steps.length - 1) replayIdx = 0;
  replayTick();
}

function stopReplayPlay() {
  replayPlaying = false;
  document.getElementById('btn-replay-play').innerHTML = '&#9654; Play';
  if (replayTimer) { clearTimeout(replayTimer); replayTimer = null; }
}

function replayTick() {
  if (!replayPlaying || !replayData) return;
  if (replayIdx >= replayData.steps.length - 1) {
    stopReplayPlay();
    return;
  }
  replayIdx++;
  showReplayFrame(true);
  replayTimer = setTimeout(replayTick, replaySpeed);
}


// ═══════════════════════════════════════════════════════════════
// KEYBOARD HANDLER
// ═══════════════════════════════════════════════════════════════

function handleDemoKey(e) {
  if (demoSubMode === 'replay') {
    switch (e.key) {
      case ' ':
        e.preventDefault();
        toggleReplayPlay();
        break;
      case 'ArrowLeft':
        e.preventDefault();
        replayStep(-1);
        break;
      case 'ArrowRight':
        e.preventDefault();
        replayStep(1);
        break;
      case 'ArrowUp':
        e.preventDefault();
        replaySpeed = Math.max(50, replaySpeed - 50);
        document.getElementById('replay-speed-slider').value = replaySpeed;
        document.getElementById('replay-speed-label').textContent = replaySpeed + 'ms';
        break;
      case 'ArrowDown':
        e.preventDefault();
        replaySpeed = Math.min(1500, replaySpeed + 50);
        document.getElementById('replay-speed-slider').value = replaySpeed;
        document.getElementById('replay-speed-label').textContent = replaySpeed + 'ms';
        break;
    }
  } else if (demoSubMode === 'live') {
    switch (e.key) {
      case ' ':
        e.preventDefault();
        toggleDemoPlay();
        break;
    }
  }
}
