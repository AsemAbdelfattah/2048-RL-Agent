// ═══════════════════════════════════════════════════════════════
// WATCH AI MODE — Live AI play + Replay browser
// ═══════════════════════════════════════════════════════════════

let demoRenderer, replayRenderer;
let demoBoard, demoScore, demoMoves, demoPlaying, demoTimer;
let demoSpeed = 300;
let demoSubMode = 'live';
let demoPrefetchPromise = null; // in-flight prefetch promise

// Replay state
let replayData = null;
let replayIdx = 0;
let replayPlaying = false;
let replayTimer = null;
let replaySpeed = 300;

function getDemoBoardSize() {
  const chrome = 150; // header + nav + section padding
  const available = window.innerHeight - chrome;
  // On mobile (stacked layout), use a smaller board to leave room for controls & quantiles
  if (window.innerWidth <= 768) {
    const mobileMax = Math.min(window.innerWidth - 32, 360);
    return Math.max(260, Math.min(mobileMax, available * 0.45));
  }
  return Math.max(340, Math.min(560, available));
}

function initDemo() {
  const size = getDemoBoardSize();
  demoRenderer = new BoardRenderer('demo-board', { size });
  if (document.getElementById('replay-board')) {
    replayRenderer = new BoardRenderer('replay-board', { size });
    fetchReplayList();
  }
  newDemoGame();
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

  demoPrefetchPromise = null;
  demoBoard = emptyBoard();
  spawnTile(demoBoard);
  spawnTile(demoBoard);
  demoScore = 0;
  demoMoves = 0;
  demoPlaying = false;
  demoRenderer.setBoard(demoBoard);
  updateDemoStats();
  // Reset quantile card state so they rebuild for the new game
  _qInitialized = false;
  _qCanvasDims = null;
  fetchInitialQuantiles();
}

async function fetchInitialQuantiles() {
  try {
    const resp = await apiFetch('/api/move', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ board: demoBoard }),
    });
    const data = await resp.json();
    renderQuantiles(data);
  } catch (e) {
    // Silently ignore — quantiles will populate once user hits Play
  }
}

// Cache DOM refs for stats to avoid getElementById on every tick
let _demoStatEls = null;
function _getDemoStatEls() {
  if (!_demoStatEls) {
    _demoStatEls = {
      score: document.getElementById('demo-score'),
      maxTile: document.getElementById('demo-max-tile'),
      moves: document.getElementById('demo-moves'),
      action: document.getElementById('demo-action'),
    };
  }
  return _demoStatEls;
}

function updateDemoStats(actionName) {
  const els = _getDemoStatEls();
  els.score.textContent = formatNumber(demoScore);
  els.maxTile.textContent = maxTile(demoBoard);
  els.moves.textContent = demoMoves;
  els.action.textContent = actionName || '-';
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
  document.getElementById('btn-demo-play').textContent = 'Pause';
  demoTick();
}

function stopDemoPlay() {
  demoPlaying = false;

  demoPrefetchPromise = null;
  document.getElementById('btn-demo-play').textContent = 'Play';
  if (demoTimer) { clearTimeout(demoTimer); demoTimer = null; }
}

function fetchMove(board) {
  return apiFetch('/api/move', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ board }),
  }).then(r => r.json());
}

let _lastQuantileRender = 0;

function _delay(ms) {
  return new Promise(resolve => { demoTimer = setTimeout(resolve, ms); });
}

async function demoTick() {
  if (!demoPlaying) return;

  try {
    // First tick has no prefetch — start a fresh fetch
    if (!demoPrefetchPromise) {
      demoPrefetchPromise = fetchMove(demoBoard);
    }

    // Wait for BOTH the speed delay and the fetch to complete in parallel
    const [data] = await Promise.all([demoPrefetchPromise, _delay(demoSpeed)]);
    demoPrefetchPromise = null;

    if (!demoPlaying) return;

    // Throttle quantile rendering at high speeds (skip if <100ms since last render)
    const now = performance.now();
    if (data.quantiles && now - _lastQuantileRender >= 100) {
      renderQuantiles(data);
      _lastQuantileRender = now;
    }

    if (data.action === -1) {
      stopDemoPlay();
      // Always render final quantiles
      if (data.quantiles) renderQuantiles(data);
      updateDemoStats('Game Over');
      if (typeof announce === 'function') announce(`AI game over. Score: ${formatNumber(demoScore)}, Max tile: ${maxTile(demoBoard)}.`);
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

    // Scale animation duration with speed — faster speed = shorter animations
    const animDur = Math.max(40, Math.min(150, demoSpeed * 0.6));
    demoRenderer.animateMove(oldBoard, data.action, demoBoard, spawnPos, animDur);
    updateDemoStats(ACTION_ARROWS[data.action]);

    if (getLegalActions(demoBoard).length === 0) {
      stopDemoPlay();
      updateDemoStats('Game Over');
      return;
    }

    // Start fetching next move immediately — runs in parallel with the
    // speed delay on the next iteration of demoTick
    demoPrefetchPromise = fetchMove(demoBoard);

    demoTick();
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
  document.getElementById('btn-replay-play').textContent = 'Pause';
  if (replayIdx >= replayData.steps.length - 1) replayIdx = 0;
  replayTick();
}

function stopReplayPlay() {
  replayPlaying = false;
  document.getElementById('btn-replay-play').textContent = 'Play';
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
// QUANTILE DISTRIBUTION VISUALIZATION
// ═══════════════════════════════════════════════════════════════

const Q_ACTION_LABELS = ['\u2191 Up', '\u2192 Right', '\u2193 Down', '\u2190 Left'];
const Q_ACTION_COLORS = ['#00d4ff', '#a78bfa', '#f87171', '#4ade80'];

let _qCardCache = {};
let _qInitialized = false;

// Display order: Up, Right, Left, Down (so Down is below Left)
const Q_DISPLAY_ORDER = [0, 1, 3, 2];

// Build all 4 action cards once; never tear down during gameplay
function _ensureQuantileCards(container) {
  if (_qInitialized) return false;
  container.innerHTML = '';
  _qCardCache = {};
  for (const a of Q_DISPLAY_ORDER) {
    const card = document.createElement('div');
    card.className = 'quantile-card';

    const header = document.createElement('div');
    header.className = 'quantile-card-header';

    const actionSpan = document.createElement('span');
    actionSpan.className = 'quantile-action';
    header.appendChild(actionSpan);

    const meanSpan = document.createElement('span');
    meanSpan.className = 'quantile-mean';
    header.appendChild(meanSpan);

    card.appendChild(header);

    const canvas = document.createElement('canvas');
    canvas.className = 'quantile-canvas';
    canvas.setAttribute('role', 'img');
    card.appendChild(canvas);

    container.appendChild(card);
    _qCardCache[a] = { card, header, canvas, actionSpan, meanSpan };
  }
  _qInitialized = true;
  return true; // DOM was just built
}

function renderQuantiles(data) {
  const container = document.getElementById('quantile-charts');
  if (!container) return;

  const quantiles = data.quantiles || {};
  const biasedValues = data.biased_values || {};
  const chosenAction = data.action;

  const actions = Object.keys(quantiles).map(Number).sort();
  if (actions.length === 0) {
    // No data — keep previous charts visible
    if (!_qInitialized) {
      container.innerHTML = '<div class="quantile-empty">No data yet</div>';
    }
    return;
  }

  let globalMin = Infinity, globalMax = -Infinity;
  actions.forEach(a => {
    const q = quantiles[a];
    q.forEach(v => {
      if (v < globalMin) globalMin = v;
      if (v > globalMax) globalMax = v;
    });
  });
  const range = globalMax - globalMin || 1;
  globalMin -= range * 0.1;
  globalMax += range * 0.1;

  const domRebuilt = _ensureQuantileCards(container);

  function updateCards() {
    for (let a = 0; a < 4; a++) {
      const cached = _qCardCache[a];
      if (!cached) continue;

      const q = quantiles[a];
      const isLegal = !!q;
      const mean = biasedValues[a] || 0;
      const isChosen = a === chosenAction;
      const color = Q_ACTION_COLORS[a];

      if (isLegal) {
        cached.card.className = 'quantile-card' + (isChosen ? ' chosen' : '');
        cached.card.style.opacity = '';
        cached.actionSpan.style.color = color;
        cached.actionSpan.textContent = Q_ACTION_LABELS[a] + (isChosen ? ' \u2713' : '');
        cached.meanSpan.textContent = 'V\u0305 = ' + mean.toFixed(1);
        cached.canvas.setAttribute('aria-label', `${Q_ACTION_LABELS[a]} quantile distribution, mean value ${mean.toFixed(1)}${isChosen ? ', chosen action' : ''}`);
        cached.canvas.style.display = '';
        drawQuantileDistribution(cached.canvas, q, globalMin, globalMax, color, isChosen);
      } else {
        cached.card.className = 'quantile-card disabled';
        cached.card.style.opacity = '0.35';
        cached.actionSpan.style.color = color;
        cached.actionSpan.textContent = Q_ACTION_LABELS[a];
        cached.meanSpan.textContent = 'N/A';
        cached.canvas.setAttribute('aria-label', `${Q_ACTION_LABELS[a]} \u2014 illegal move`);
        // Clear canvas for illegal action
        const ctx = cached.canvas.getContext('2d');
        ctx.clearRect(0, 0, cached.canvas.width, cached.canvas.height);
      }
    }
  }

  if (domRebuilt) {
    requestAnimationFrame(updateCards);
  } else {
    updateCards();
  }
}

// Cache canvas dimensions to avoid costly getBoundingClientRect on every tick
let _qCanvasDims = null;
let _qCanvasDimsTime = 0;

function _getCanvasDims(canvas) {
  const now = performance.now();
  // Refresh cached dimensions at most once per second or on first call
  if (!_qCanvasDims || now - _qCanvasDimsTime > 1000) {
    canvas.style.width = '';
    canvas.style.height = '';
    const rect = canvas.getBoundingClientRect();
    _qCanvasDims = { w: Math.round(rect.width) || 280, h: Math.round(rect.height) || 48 };
    _qCanvasDimsTime = now;
  }
  return _qCanvasDims;
}

function drawQuantileDistribution(canvas, quantiles, globalMin, globalMax, color, isChosen) {
  const ctx = canvas.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  const dims = _getCanvasDims(canvas);
  const W = dims.w;
  const H = dims.h;
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  canvas.style.width = W + 'px';
  canvas.style.height = H + 'px';
  ctx.scale(dpr, dpr);

  const range = globalMax - globalMin || 1;
  const pad = { left: 4, right: 4, top: 6, bottom: 14 };
  const cW = W - pad.left - pad.right;
  const cH = H - pad.top - pad.bottom;

  ctx.fillStyle = 'rgba(18, 18, 31, 0.6)';
  ctx.fillRect(0, 0, W, H);

  const alpha = isChosen ? 0.6 : 0.35;
  const fillAlpha = isChosen ? 0.2 : 0.08;

  const numBins = 25;
  const bins = new Array(numBins).fill(0);
  quantiles.forEach(v => {
    const normalized = (v - globalMin) / range;
    const bin = Math.min(numBins - 1, Math.max(0, Math.floor(normalized * numBins)));
    bins[bin]++;
  });
  const maxBin = Math.max(...bins, 1);

  const barW = cW / numBins;

  ctx.beginPath();
  ctx.moveTo(pad.left, pad.top + cH);
  for (let i = 0; i < numBins; i++) {
    const x = pad.left + i * barW + barW / 2;
    const barH = (bins[i] / maxBin) * cH;
    const y = pad.top + cH - barH;
    ctx.lineTo(x, y);
  }
  ctx.lineTo(pad.left + cW, pad.top + cH);
  ctx.closePath();
  ctx.fillStyle = color + Math.round(fillAlpha * 255).toString(16).padStart(2, '0');
  ctx.fill();

  ctx.beginPath();
  for (let i = 0; i < numBins; i++) {
    const x = pad.left + i * barW + barW / 2;
    const barH = (bins[i] / maxBin) * cH;
    const y = pad.top + cH - barH;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = color;
  ctx.lineWidth = isChosen ? 2 : 1.2;
  ctx.stroke();

  ctx.fillStyle = color + (isChosen ? 'aa' : '55');
  quantiles.forEach(v => {
    const x = pad.left + ((v - globalMin) / range) * cW;
    ctx.fillRect(x - 0.5, pad.top + cH + 2, 1, 4);
  });

  const meanVal = quantiles.reduce((s, v) => s + v, 0) / quantiles.length;
  const meanX = pad.left + ((meanVal - globalMin) / range) * cW;
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(meanX, pad.top);
  ctx.lineTo(meanX, pad.top + cH);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = '#5a5a7a';
  ctx.font = '9px Inter, sans-serif';
  ctx.textAlign = 'left';
  ctx.fillText(globalMin.toFixed(0), pad.left, H - 1);
  ctx.textAlign = 'right';
  ctx.fillText(globalMax.toFixed(0), W - pad.right, H - 1);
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
